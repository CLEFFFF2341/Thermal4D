"""Calibrate convex mixtures of center displacements using held-out optimization RGB views."""
import argparse
import json
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.optimize import minimize

import gaussian_cpu_render as renderer

PROPOSALS = ("rgb_only", "curvature_only", "candidate", "wrongtime")
COLUMNS = ("zero", "curvature_only", "candidate", "wrongtime")
ALLOWED = {"rgb_only": (0,), "curvature_only": (0, 1), "candidate": (0, 1, 2), "wrongtime": (0, 1, 3)}
GROUP_NAMES = ("bright_long", "bright_short", "dark_long", "dark_short")
TERMS = ("rgb", "dark_dx", "dark_dy")
LUMA = np.array([.2126, .7152, .0722], np.float32)


def point_groups(base):
    dc, variance = base["sh0"], base["temporal_variance"]
    if (dc.shape != (len(variance), 1, 3) or variance.ndim != 1 or np.any(variance <= 0)
            or not np.isfinite(variance).all() or not np.isfinite(dc).all()):
        raise ValueError("Expected finite diffuse SH and positive temporal variance for every point")
    diffuse = np.clip(.5 + np.float32(.28209479177387814) * dc[:, 0], 0, 1)
    dark = diffuse @ LUMA < .2
    short = np.sqrt(variance) < 1 / 16
    labels = 2 * dark.astype(np.int8) + short.astype(np.int8)
    return labels, np.bincount(labels, minlength=4)


def check_inputs(proposals, labels):
    if (labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer)
            or np.any((labels < 0) | (labels >= 4)) or set(proposals) != set(PROPOSALS)):
        raise ValueError("Expected four native point groups and four displacement proposals")
    for name, points in proposals.items():
        if points.shape != (len(labels), 3) or points.dtype != np.float32 or not np.isfinite(points).all():
            raise ValueError(f"Expected finite FP32 [N,3] additive displacements for {name}")


def render_rgb(base, means, row):
    model = dict(base, means=means)
    ids, splats, camera = renderer.project(model, row)
    colors = renderer._rgb_sh(model, ids, camera)
    rgb, trans = renderer.blend(splats, colors, np.zeros(3, np.float32), renderer.HEIGHT, renderer.WIDTH)
    if not np.isfinite(rgb).all() or not np.isfinite(trans).all():
        raise ArithmeticError("Nonfinite center-mixture raster output")
    return np.clip(rgb, 0, 1, out=rgb)


def response_images(base, proposals, labels, row):
    """Return Q0 and 16 exact single-group image changes in group-major order."""
    check_inputs(proposals, labels)
    original = base["means"]
    if original.dtype != np.float32 or original.shape != (len(labels), 3):
        raise ValueError("Model and displacement row identities differ")
    with np.errstate(over="raise", invalid="raise"):
        rgb_means = original + proposals["rgb_only"]
        ref = render_rgb(base, rgb_means, row)
        responses = np.empty((*ref.shape, 16), np.float32)
        trial = rgb_means.copy()
        for group in range(4):
            ids = np.flatnonzero(labels == group)
            for column, name in enumerate(COLUMNS):
                trial[ids] = original[ids] if name == "zero" else original[ids] + proposals[name][ids]
                responses[..., 4*group + column] = render_rgb(base, trial, row) - ref
            trial[ids] = rgb_means[ids]
    return ref, responses


class CalibrationStats:
    """Add raw per-term weighted scalar sums; normalize once after every view has contributed."""
    def __init__(self):
        self.views = 0
        self.counts = np.zeros(3, np.int64)
        self.weight_sums = np.zeros(3)
        self.gram = np.zeros((3, 16, 16))
        self.rhs = np.zeros((3, 16))
        self.base_error = np.zeros(3)

    def _add_term(self, index, design, residual):
        x = design.reshape(-1, 16)
        y = residual.reshape(-1)
        self.counts[index] += len(y)
        for start in range(0, len(y), 8192):
            a = x[start:start + 8192].astype(np.float64)
            b = y[start:start + 8192]
            weight = 1 / np.sqrt(b*b + .01**2)
            self.weight_sums[index] += weight.sum()
            self.gram[index] += a.T @ (weight[:, None] * a)
            self.rhs[index] += a.T @ (weight * b)
            self.base_error[index] += weight @ (b*b)

    def add(self, q0, responses, target_rgb):
        if (q0.ndim != 3 or q0.shape[-1] != 3 or q0.shape != target_rgb.shape
                or responses.shape != (*q0.shape, 16) or not np.isfinite(responses).all()
                or not np.isfinite(q0).all() or not np.isfinite(target_rgb).all()
                or np.any((q0 < 0) | (q0 > 1)) or np.any((target_rgb < 0) | (target_rgb > 1))):
            raise ValueError("Expected bounded finite RGB HWC and HWCx16 finite response images")
        residual = target_rgb.astype(np.float64) - q0
        dark = target_rgb @ LUMA < .2
        self._add_term(0, responses, residual)
        for term, axis, mask in ((1, 1, dark[:, :-1] & dark[:, 1:]), (2, 0, dark[:-1] & dark[1:])):
            # Select both endpoints before differencing so bright/dark boundary edges are excluded.
            first = [slice(None)] * 2
            second = list(first)
            first[axis], second[axis] = slice(None, -1), slice(1, None)
            a = responses[tuple(first)][mask].astype(np.float64)
            b = responses[tuple(second)][mask]
            design = np.subtract(b, a, out=a)
            self._add_term(term, design, np.diff(residual, axis=axis)[mask])
        self.views += 1


def project_simplex(row):
    """Euclidean projection onto x >= 0, sum(x) <= 1."""
    positive = np.maximum(row, 0)
    if positive.sum() <= 1:
        return positive
    sorted_row = np.sort(row)[::-1]
    levels = (np.cumsum(sorted_row) - 1) / np.arange(1, len(row) + 1)
    threshold = levels[np.flatnonzero(sorted_row > levels)[-1]]
    projected = np.maximum(row - threshold, 0)
    excess = projected.sum() - 1
    if excess > 0:
        projected[np.argmax(projected)] -= excess
    return projected


def solve_head(gram, rhs, allowed):
    columns = (4*np.arange(4)[:, None] + allowed).ravel()
    h = gram[np.ix_(columns, columns)]
    b = rhs[columns]
    scale = max(float(np.linalg.norm(h, 2)), float(np.max(np.abs(b))))
    values = np.zeros(len(columns))
    iterations = 0
    if scale > 0:
        h, b = h / scale, b / scale
        sums = np.kron(np.eye(4), np.ones(len(allowed)))
        opt = minimize(lambda x: .5 * x @ h @ x - x @ b, values, jac=lambda x: h @ x - b,
                       method="SLSQP", bounds=[(0., 1.)] * len(columns),
                       constraints=[dict(type="ineq", fun=lambda x: 1 - sums @ x, jac=lambda x: -sums)],
                       options=dict(ftol=1e-14, maxiter=1000))
        if not opt.success or not np.isfinite(opt.x).all():
            raise ArithmeticError(f"Simplex least-squares solver failed: {opt.message}")
        values = np.stack([project_simplex(row) for row in opt.x.reshape(4, -1)]).ravel()
        iterations = int(opt.nit)
    rows = values.reshape(4, -1)
    gradient = (h @ values - b).reshape(4, -1)
    # Linear minimization over each group's simplex, including its zero vertex (all RGB).
    gap = float(np.sum(rows * gradient) - np.minimum(0, gradient.min(axis=1)).sum())
    if gap < -1e-12 or gap > 2e-6 or np.min(rows) < 0 or np.max(rows.sum(axis=1)) > 1 + 1e-14:
        raise ArithmeticError(f"Simplex feasibility or normalized first-order optimality failed (gap {gap})")
    result = np.zeros((4, 4))
    result[:, allowed] = rows
    info = dict(solver="SLSQP", iterations=iterations, normalization_scale=scale,
                normalized_frank_wolfe_gap=gap, frank_wolfe_gap=scale*gap,
                min_coefficient=float(rows.min()), max_group_sum=float(rows.sum(axis=1).max()))
    return result, info


def fit_coefficients(stats):
    if stats.views == 0 or np.any(stats.counts == 0) or np.any(stats.weight_sums <= 0):
        raise ValueError("All three loss terms must have calibration samples")
    norm = stats.weight_sums
    blocks = stats.gram / norm[:, None, None]
    rhs = stats.rhs / norm[:, None]
    before = stats.base_error / norm
    full = blocks.sum(axis=0)
    ridge = float(.001 * np.trace(full) / 16)
    normal = .5 * (full + full.T) + ridge * np.eye(16)
    cross = rhs.sum(axis=0)
    if not np.isfinite(normal).all() or not np.isfinite(cross).all():
        raise ArithmeticError("Nonfinite calibration normal equations")
    coeffs = {}
    diag = dict(views=stats.views, groups=list(GROUP_NAMES), columns=list(COLUMNS), terms=list(TERMS),
                counts=stats.counts.tolist(), weight_sums=norm.tolist(), ridge=ridge,
                normalized_gram_by_term=blocks.tolist(), normalized_rhs_by_term=rhs.tolist(),
                baseline_error_by_term=before.tolist(), arms={})
    for name, allowed in ALLOWED.items():
        coeffs[name], info = solve_head(normal, cross, np.array(allowed))
        v = coeffs[name].ravel()
        after = before - 2*rhs @ v + np.einsum("i,tij,j->t", v, blocks, v)
        objective = float(after.sum() + ridge * (v @ v))
        info.update(baseline_objective=float(before.sum()), fitted_objective=objective,
                    predicted_reduction=float(before.sum())-objective, fitted_error_by_term=after.tolist(),
                    predicted_data_reduction=float((before-after).sum()),
                    remaining_rgb_weights=(1-coeffs[name].sum(axis=1)).tolist())
        diag["arms"][name] = info
    return coeffs, diag


def mix_displacements(full_proposals, labels, coeffs):
    """Apply the fixed per-point group coefficients to independently supplied full-training proposals."""
    check_inputs(full_proposals, labels)
    if set(coeffs) != set(ALLOWED):
        raise ValueError("Expected all four calibrated heads")
    output = {}
    for arm, active in ALLOWED.items():
        w = np.asarray(coeffs[arm], dtype=np.float64)
        if (w.shape != (4, 4) or not np.isfinite(w).all() or np.min(w) < 0
                or np.any(w.sum(axis=1) > 1 + 1e-14) or np.any(w[:, [c for c in range(4) if c not in active]])):
            raise ValueError(f"Invalid mixture coefficients for {arm}")
        result = np.empty_like(full_proposals["rgb_only"])
        for group in range(4):
            ids = np.flatnonzero(labels == group)
            delta = max(0., 1 - w[group].sum()) * full_proposals["rgb_only"][ids].astype(np.float64)
            for c in active:
                if c:  # The zero proposal has exactly zero displacement.
                    delta += w[group, c] * full_proposals[COLUMNS[c]][ids].astype(np.float64)
            result[ids] = delta
        output[arm] = result
    return output


def self_check():
    from unittest.mock import patch

    rng = np.random.default_rng(734)
    labels = np.arange(4, dtype=np.int8)
    means = np.array([[-.08, 0, 1.9], [.02, .02, 1.92], [.05, -.01, 1.91], [.15, -.1, 2.1]], np.float32)
    sh0 = np.broadcast_to(np.array([.3, .4, -1.6, -1.8], np.float32)[:, None, None], (4, 1, 3)).copy()
    base = dict(means=means, means_t=np.zeros(4, np.float32), velocity=np.zeros((4, 3), np.float32),
                covariance=np.tile(np.array([.002, 0, 0, .002, 0, .002], np.float32), (4, 1)),
                temporal_variance=np.array([.25, .001, .25, .001], np.float32), valid=np.ones(4, bool),
                opacity=np.full(4, .9, np.float32), sh_degree=1, sh0=sh0, thermal_dc=sh0,
                shrest=rng.normal(0, .3, (4, 3, 3)).astype(np.float32))
    groups, counts = point_groups(base)
    assert np.array_equal(groups, labels) and np.array_equal(counts, [1]*4)
    proposals = {n: rng.normal(0, .04, (4, 3)).astype(np.float32) for n in PROPOSALS}
    row = dict(focal=60., c2w=np.eye(4).tolist(), timestamp=0.)
    with patch("gaussian_cpu_render.project", wraps=renderer.project) as project:
        q, changes = response_images(base, proposals, groups, row)
        assert project.call_count == 17
    max_response_error = 0.
    for group in groups:
        for c, name in enumerate(COLUMNS):
            moved = means + proposals["rgb_only"]
            moved[group] = means[group] if c == 0 else means[group] + proposals[name][group]
            prediction, _, _ = renderer.render_view(dict(base, means=moved), row)
            error = np.max(np.abs(prediction.astype(np.float64) - q - changes[..., 4*group+c]))
            max_response_error = max(max_response_error, float(error))
    assert max_response_error < 1e-7

    stats = CalibrationStats()
    direct = [[], [], []]
    for size in ((7, 9), (6, 8)):
        dark_seed = rng.uniform(size=size) < .55
        gt = np.where(dark_seed[..., None], .12, .55) + rng.uniform(-.01, .01, (*size, 3))
        gt = gt.astype(np.float32)
        ref = gt + rng.uniform(-.02, .02, gt.shape).astype(np.float32)
        x = rng.uniform(-.03, .03, (*gt.shape, 16)).astype(np.float32)
        stats.add(ref, x, gt)
        for iy, ix, chan in np.ndindex(gt.shape):
            y = float(gt[iy, ix, chan]) - ref[iy, ix, chan].item()
            a = x[iy, ix, chan].astype(float)
            direct[0].append((a, y))
            for term, jy, jx in ((1, iy, ix+1), (2, iy+1, ix)):
                if jy >= size[0] or jx >= size[1] or not (dark_seed[iy, ix] and dark_seed[jy, jx]):
                    continue
                new_y = float(gt[jy, jx, chan]) - ref[jy, jx, chan].item()
                direct[term].append((x[jy, jx, chan].astype(float)-a, new_y-y))
    coeffs, diag = fit_coefficients(stats)
    for term, samples in enumerate(direct):
        a = np.array([row[0] for row in samples])
        y = np.array([row[1] for row in samples])
        w = 1/np.hypot(y, .01)
        assert len(y) == stats.counts[term]
        np.testing.assert_allclose(stats.gram[term], a.T @ (w[:, None]*a), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(stats.rhs[term], a.T @ (w*y), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(stats.base_error[term], w @ (y*y), rtol=1e-12)
    assert all(v["predicted_reduction"] >= -1e-13 for v in diag["arms"].values())
    # Independent known solution for a separable convex QP with tight simplex faces.
    b = np.tile([.9, .7, -.1, .4], 4)
    expected = {"rgb_only": [.9, 0, 0, 0], "curvature_only": [.6, .4, 0, 0],
                "candidate": [.6, .4, 0, 0], "wrongtime": [17/30, 11/30, 0, 2/30]}
    max_coeff_error = 0.
    for arm, allowed in ALLOWED.items():
        v, _ = solve_head(np.eye(16), b, np.array(allowed))
        max_coeff_error = max(max_coeff_error, float(np.max(np.abs(v - expected[arm]))))
    assert max_coeff_error < 1e-7
    full = {k: (2*p + .012).astype(np.float32) for k, p in proposals.items()}
    outputs = mix_displacements(full, groups, coeffs)
    for arm, weights in coeffs.items():
        for i in groups:
            five = np.stack([full["rgb_only"][i], np.zeros(3), *(full[k][i] for k in COLUMNS[1:])])
            fractions = np.r_[1-weights[i].sum(), weights[i]]
            assert np.min(fractions) >= -1e-14
            np.testing.assert_allclose(outputs[arm][i], fractions @ five, atol=5e-8, rtol=1e-6)
    return dict(scope="Synthetic Gaussians, normalized RGB, and analytic constrained QP; no training or test data",
                per_view_full_renders=17, groups=counts.tolist(), max_response_abs_error=max_response_error,
                sample_counts=stats.counts.tolist(), max_analytic_coefficient_error=max_coeff_error,
                normalized_optimality_gaps={n: a["normalized_frank_wolfe_gap"] for n, a in diag["arms"].items()},
                calibrated_objective_reduction={n: a["predicted_reduction"] for n, a in diag["arms"].items()},
                transferred_full_proposals_verified=True)


if __name__ == "__main__":
    from pathlib import Path
    from build_gaussian_cpu_blend import sha

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true", required=True)
    parser.add_argument("--out", type=Path, help="Optional new synthetic verification receipt")
    args = parser.parse_args()
    result = self_check()
    result["source_sha256"] = {p.name: sha(p) for p in (Path(__file__), Path(renderer.__file__),
                               Path(renderer.__file__).with_name("build_gaussian_cpu_blend.py"), renderer.DLL)}
    result["passed"] = True
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write("\n")
    print(json.dumps(result, indent=2))
