"""Fit a local detail transfer from a rendered three-channel guide to RGB."""
from dataclasses import dataclass

import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
BASIS_NAMES = ("rgb_detail", "guide_detail", "dark_rgb_detail", "dark_guide_detail")
TERM_NAMES = ("rgb", "horizontal_gradient", "vertical_gradient")


def _image(array):
    if (array.ndim != 3 or array.shape[-1] != 3 or array.dtype != np.float32
            or min(array.shape[:2]) < 2 or not np.isfinite(array).all()):
        raise ValueError("Expected a finite float32 HxWx3 image, H,W >= 2")


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def basis(rgb, guide):
    """Return four RGB-vector bases, shape (height, width, 3, 4). Inputs use unit intensity."""
    _image(rgb)
    _image(guide)
    if rgb.shape != guide.shape:
        raise ValueError("Guide and RGB image shapes differ")
    # Subtracting a constant preserves covariance and every high-pass value
    # while making a spatially constant channel give exactly zero detail.
    q = rgb - rgb[0, 0]
    g = guide - guide[0, 0]
    rgb_detail = q - _blur(q, 1.)
    high_g = g - _blur(g, 1.)
    mean_q = _blur(q, 2.)
    mean_g = _blur(g, 2.)
    variance = np.maximum(_blur(g * g, 2.) - mean_g * mean_g, 0.)
    transfer = np.zeros_like(rgb)
    for k in range(3):
        covariance = _blur(q * g[:, :, k:k+1], 2.) - mean_q * mean_g[:, :, k:k+1]
        slope = covariance / (variance[:, :, k:k+1] + .025**2)
        transfer += slope * high_g[:, :, k:k+1]
    transfer /= 3.
    gate = np.clip((.4 - rgb @ LUMA) / .2, 0., 1.)[..., None]
    return np.stack((rgb_detail, transfer, gate * rgb_detail, gate * transfer), axis=-1)


@dataclass
class FitStatistics:
    count: np.ndarray
    gram: np.ndarray
    cross: np.ndarray


def new_stats():
    return FitStatistics(np.zeros(3, np.int64), np.zeros((3, 4, 4), np.float64), np.zeros((3, 4), np.float64))


def _add(stats, term, x, y):
    # Contract in float64. Each view produces just three 4x4 Gram matrices.
    x = x.reshape(-1, 4)
    y = y.reshape(-1)
    stats.count[term] += y.size
    stats.gram[term] += np.einsum("ni,nj->ij", x, x, dtype=np.float64, optimize=False)
    stats.cross[term] += np.einsum("ni,n->i", x, y, dtype=np.float64, optimize=False)


def accumulate(stats, basis, target_minus_rgb):
    """Pool sufficient statistics for residual values and each axis of forward differences."""
    _image(target_minus_rgb)
    if basis.shape != target_minus_rgb.shape + (4,) or basis.dtype != np.float32 or not np.isfinite(basis).all():
        raise ValueError("Expected finite float32 HxWx3x4 basis")
    _add(stats, 0, basis, target_minus_rgb)
    for term, axis in ((1, 1), (2, 0)):
        _add(stats, term, np.diff(basis, axis=axis), np.diff(target_minus_rgb, axis=axis))
    return stats


def solve(stats):
    """Solve the normalized three-term objective, with one common ridge penalty and no intercept."""
    if np.any(stats.count <= 0):
        raise ValueError("No samples for at least one fit term")
    gram = np.sum(stats.gram / stats.count[:, None, None], axis=0)
    cross = np.sum(stats.cross / stats.count[:, None], axis=0)
    ridge = .001 * np.trace(gram) / 4
    if ridge == 0:
        return np.zeros(4, np.float64)
    coefficients = np.linalg.solve(gram + ridge * np.eye(4), cross)
    if not np.isfinite(coefficients).all():
        raise ArithmeticError("Nonfinite detail-transfer coefficients")
    return coefficients


def predict(rgb, basis, coeff):
    """Apply a bounded correction in unit-intensity RGB space."""
    _image(rgb)
    coeff = np.asarray(coeff, np.float64)
    if (basis.shape != rgb.shape + (4,) or basis.dtype != np.float32 or coeff.shape != (4,)
            or not np.isfinite(basis).all() or not np.isfinite(coeff).all()):
        raise ValueError("Invalid basis or coefficients")
    correction = np.einsum("...k,k->...", basis, coeff, dtype=np.float64, optimize=False)
    return np.clip(rgb + np.clip(correction, -.05, .05), 0., 1.).astype(np.float32)
