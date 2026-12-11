"""Fit local motion between training anchors using within-modality residuals."""
import cv2
import numpy as np

if __package__:
    from . import ir_temporal_anchors as anchors
else:
    import ir_temporal_anchors as anchors


def _terms(first, second, landing, valid):
    """Five weighted entries of JᵀJ and Jᵀr at the unmodified RGB flow."""
    residual = anchors.warp(second, landing) - first
    derivatives = (
        cv2.Sobel(second, cv2.CV_32F, dx, dy, ksize=3, scale=1/8, borderType=cv2.BORDER_REFLECT)
        for dx, dy in ((1, 0), (0, 1))
    )
    gx, gy = (anchors.warp(axis, landing) for axis in derivatives)
    # One Charbonnier IRLS weight per modality/pixel in [0,1] intensity units.
    weight = valid / np.sqrt(np.mean(residual**2, axis=-1) + .03**2)
    entries = (gx * gx, gx * gy, gy * gy, gx * residual, gy * residual)
    return np.stack([weight * np.mean(entry, axis=-1) for entry in entries], axis=-1)


def _update(raw, landing, valid, terms):
    # Minimize sum_m G_sigma=2 [w_m mean_c (r_m + J_m delta)^2]
    # + .01 ||delta||². Samples outside valid have zero weight in the window.
    xx, xy, yy, xr, yr = np.moveaxis(anchors._blur(terms, 2.), -1, 0)
    xx, yy = xx + .01, yy + .01
    determinant = xx * yy - xy**2
    dx = (xy * yr - yy * xr) / determinant
    dy = (xy * xr - xx * yr) / determinant
    scale = .75 / np.maximum(.75, np.hypot(dx, dy))
    delta = np.stack((dx * scale, dy * scale), axis=-1)
    if not np.isfinite(delta).all():
        raise ArithmeticError("Nonfinite local motion correction")
    accepted = valid & anchors._inside(landing + delta)
    return raw + np.where(accepted[..., None], delta, np.float32(0))


def _fit_direction(raw, rgb_a, rgb_b, ir_a, ir_b, wrong_a, wrong_b):
    landing = anchors.GRID + raw
    valid = anchors._inside(anchors.GRID) & anchors._inside(landing)
    rgb = _terms(rgb_a, rgb_b, landing, valid)
    # RGB and thermal each contribute one three-channel mean with coefficient 1.
    correct = _terms(ir_a, ir_b, landing, valid)
    wrong = _terms(wrong_a, wrong_b, landing, valid)
    return {
        "raw": raw,
        "rgb_only": _update(raw, landing, valid, rgb),
        "candidate": _update(raw, landing, valid, rgb + correct),
        "wrongtime": _update(raw, landing, valid, rgb + wrong),
    }


def fit_pair(rgbA, rgbB, irA, irB, wrongA, wrongB):
    """Return four float32 (A→B, B→A) fields from a common DIS-medium pair."""
    for image in (rgbA, rgbB, irA, irB, wrongA, wrongB):
        anchors._check_rgb(image)
    raw_ab, raw_ba = anchors._dis_pair(rgbA, rgbB)
    ab = _fit_direction(raw_ab, rgbA, rgbB, irA, irB, wrongA, wrongB)
    ba = _fit_direction(raw_ba, rgbB, rgbA, irB, irA, wrongB, wrongA)
    return {name: (ab[name], ba[name]) for name in ab}


def predict_pair(left, right, flow_pair, fraction, base=None):
    """Predict RGB from the registered anchor pair; use base only where both warps fail."""
    for image in (left, right):
        anchors._check_rgb(image)
    if base is not None:
        anchors._check_rgb(base)
    if not 0 <= fraction <= 1:
        raise ValueError("Interpolation fraction outside [0,1]")
    if fraction in (0, 1):
        image = left if fraction == 0 else right
        return image.copy(), {"both": 0, "single": image.shape[0] * image.shape[1], "missing": 0}
    lr, rl = flow_pair
    for flow in flow_pair:
        if flow.shape != anchors.GRID.shape or flow.dtype != np.float32 or not np.isfinite(flow).all():
            raise ValueError("Expected finite 320x240 float32 two-channel flow")
    lm, lv = anchors._inverse_fractional(lr, rl, fraction)
    rm, rv = anchors._inverse_fractional(rl, lr, 1 - fraction)
    left_warp, right_warp = anchors.warp(left, lm), anchors.warp(right, rm)
    result = (1 - fraction) * left_warp + fraction * right_warp
    result[lv & ~rv] = left_warp[lv & ~rv]
    result[rv & ~lv] = right_warp[rv & ~lv]
    missing = ~lv & ~rv
    if base is None:
        result[missing] = (1 - fraction) * left[missing] + fraction * right[missing]
    else:
        result[missing] = base[missing]
    counts = {"both": int((lv & rv).sum()), "single": int((lv ^ rv).sum()), "missing": int(missing.sum())}
    return result, counts
