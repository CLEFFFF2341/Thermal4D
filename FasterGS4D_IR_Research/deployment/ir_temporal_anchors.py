"""RGB-only temporal anchors for the offline HairDryerDark sequence."""
from bisect import bisect_left, bisect_right
from pathlib import Path
import re
from typing import NamedTuple

import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
LUMA = np.array([.2126, .7152, .0722], np.float32)
HEIGHT, WIDTH = 240, 320
YY, XX = np.indices((HEIGHT, WIDTH), dtype=np.float32)
GRID = np.stack((XX, YY), axis=-1)
FEATURE_NAMES = ("luma", "chroma_range", "base_detail", "transfer_detail", "anchor_detail_disagreement",
                 "anchor_lowpass_disagreement", "base_to_anchor_lowpass", "max_fb_error", "max_flow_length")


def frame_key(row):
    name = Path(row["rgb"]).stem
    match = re.search(r"_(left|right)_rgb_(\d+)$", name)
    if not match:
        raise ValueError(f"Unknown camera/frame: {name}")
    time_id = int(match[2])
    if abs(float(row["timestamp"]) * 736 - time_id) > 1e-6:
        raise ValueError(f"Inconsistent time: {name}")
    return match[1], time_id


def anchor_index(rows):
    by_camera = {"left": {}, "right": {}}
    for row in rows:
        camera, time_id = frame_key(row)
        if time_id in by_camera[camera]:
            raise ValueError(f"Duplicate anchor: {camera} {time_id}")
        by_camera[camera][time_id] = row
    return {camera: (sorted(mapping), mapping) for camera, mapping in by_camera.items()}


def bracket(index, camera, time_id):
    """Select strict same-camera predecessor and successor of the query."""
    times, rows = index[camera]
    before, after = bisect_left(times, time_id) - 1, bisect_right(times, time_id)
    left = rows[times[before]] if before >= 0 else None
    right = rows[times[after]] if after < len(times) else None
    if left is None and right is None:
        raise ValueError(f"No other same-camera anchors: {camera} {time_id}")
    if left is None:
        return None, right, 1.
    if right is None:
        return left, None, 0.
    return left, right, (time_id - times[before]) / (times[after] - times[before])


def _check_rgb(image):
    if (image.shape != (HEIGHT, WIDTH, 3) or image.dtype != np.float32
            or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1):
        raise ValueError("Expected finite 320x240 RGB float32 in [0,1]")


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def highpass(image):
    return image - _blur(image, 1.2)


def warp(source, mapping):
    """Sample source at mapping[..., (x,y)]. Validity is supplied separately."""
    return cv2.remap(source, mapping, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _gray(image):
    return np.rint(255 * _blur(image @ LUMA, 1.)).astype(np.uint8)


def _dis_pair(first, second):
    a, b = _gray(first), _gray(second)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward, backward = dis.calc(a, b, None), dis.calc(b, a, None)
    if not (np.isfinite(forward).all() and np.isfinite(backward).all()):
        raise ArithmeticError("Nonfinite DIS flow")
    return forward, backward


def _length(field):
    return np.hypot(field[..., 0], field[..., 1])


def _inside(mapping):
    x, y = mapping[..., 0], mapping[..., 1]
    return (x >= 0) & (y >= 0) & (x < WIDTH - 1) & (y < HEIGHT - 1)


def _fb(forward, backward, start):
    motion = warp(forward, start)
    landing = start + motion
    closure = motion + warp(backward, landing)
    error = _length(closure)
    valid = _inside(start) & _inside(landing) & _inside(start + closure) & (error <= 1.5)
    return landing, motion, error, valid


class Alignment(NamedTuple):
    detail: np.ndarray
    features: np.ndarray
    valid: np.ndarray
    left_map: np.ndarray
    right_map: np.ndarray


def _color_energy(color):
    return np.log1p(255 * np.sqrt(np.mean(color * color, axis=-1)))


def align(query_rgb, left_rgb, right_rgb, fraction):
    """Align two training references to the RGB query and transfer a local detail band."""
    if not 0 <= fraction <= 1:
        raise ValueError("Interpolation fraction outside [0,1]")
    for rgb in (query_rgb, left_rgb, right_rgb):
        _check_rgb(rgb)
    lm, lf, le, lv = _fb(*_dis_pair(query_rgb, left_rgb), GRID)
    rm, rf, re_, rv = _fb(*_dis_pair(query_rgb, right_rgb), GRID)
    valid = lv & rv
    qh = highpass(query_rgb)
    lh, rh = highpass(left_rgb), highpass(right_rgb)
    ll, rl = warp(left_rgb - lh, lm), warp(right_rgb - rh, rm)
    lh, rh = warp(lh, lm), warp(rh, rm)
    detail = (1 - fraction) * lh + fraction * rh - qh
    low_difference = (1 - fraction) * ll + fraction * rl - (query_rgb - qh)
    features = np.stack((
        query_rgb @ LUMA, np.ptp(query_rgb, axis=2), _color_energy(qh), _color_energy(detail),
        _color_energy(lh - rh), _color_energy(ll - rl), _color_energy(low_difference),
        np.log1p(np.maximum(le, re_)), np.log1p(np.maximum(_length(lf), _length(rf))),
    ), axis=-1)
    detail[~valid] = 0.
    return Alignment(detail, features, valid, lm, rm)


def _inverse_fractional(forward, backward, fraction):
    # Solve p + fraction * F(p) = destination for the source point p.
    p = GRID.copy()
    for _ in range(3):
        p = GRID - fraction * warp(forward, p)
    _, motion, _, valid = _fb(forward, backward, p)
    return p, valid & (_length(p + fraction * motion - GRID) <= 1.5)


def interpolate(left_rgb, right_rgb, fraction):
    """Interpolate using only reference RGB and time. No query image or pose required."""
    _check_rgb(left_rgb)
    _check_rgb(right_rgb)
    if not 0 <= fraction <= 1:
        raise ValueError("Interpolation fraction outside [0,1]")
    if fraction == 0:
        return left_rgb.copy()
    if fraction == 1:
        return right_rgb.copy()
    lr, rl = _dis_pair(left_rgb, right_rgb)
    lm, lv = _inverse_fractional(lr, rl, fraction)
    rm, rv = _inverse_fractional(rl, lr, 1 - fraction)
    left, right = warp(left_rgb, lm), warp(right_rgb, rm)
    estimate = (1 - fraction) * left + fraction * right
    estimate[lv & ~rv] = left[lv & ~rv]
    estimate[rv & ~lv] = right[rv & ~lv]
    missing = ~lv & ~rv
    estimate[missing] = (1 - fraction) * left_rgb[missing] + fraction * right_rgb[missing]
    return estimate
