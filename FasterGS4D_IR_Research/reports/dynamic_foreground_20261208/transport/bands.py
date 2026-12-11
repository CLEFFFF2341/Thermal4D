"""Train-only calibration of image-based rendering in three spatial frequency bands."""
from experiment import ART, Camera, FAMILIES, ROOT, SUITE, Transport, decode, read, read_manifest
from transport import length, project, warp
import hashlib
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from plyfile import PlyData
from scipy.optimize import minimize

sys.path.insert(0, str(ROOT / "deployment"))
from ir_temporal_anchors import interpolate

MODELS = ("reference", *FAMILIES)
MODES = ("rgb", "ir")
BAND_NAMES = ("low", "mid", "high")
NGROUPS = 8


def unpack(path, count):
    with ZipFile(path) as z:
        return [decode(z.read(f"{i:05d}.png")) for i in range(count)]


def gray(value):
    return cv2.cvtColor(np.rint(value).clip(0, 255).astype("u1"), cv2.COLOR_RGB2GRAY)


def blur(value, sigma):
    return cv2.GaussianBlur(value, (0, 0), sigma)


def bands(image):
    image = image.astype("f4")
    middle, low = blur(image, .8), blur(image, 3.0)
    return (low, middle - low, image - middle)


def contexts(ref, raw, motion):
    y = ref @ np.array([.2126, .7152, .0722], "f4")
    gx, gy = np.gradient(blur(y, .8))
    dark = np.clip((80 - blur(y, 1.5)) / 45, 0, 1)
    contour = np.clip(blur(np.hypot(gx, gy), 1.3) / 12, 0, 1)
    changing = np.clip(1 - motion.confidence[..., 0] + blur(abs(ref - raw).mean(axis=2), 1.5) / 18, 0, 1)
    return np.stack([d * c * v for d in (1 - dark, dark) for c in (1 - changing, changing)
                     for v in (1 - contour, contour)], axis=-1)


class Bank:
    def __init__(self, scene, load_native_train=False):
        self.scene = scene
        self.data, self.rows, self.ready = read_manifest(scene)
        hashes = read(SUITE / "geometry" / scene / "aligned_png_sha256.json")
        self.colors = []
        for r in self.rows["train"]:
            blob = (self.data / "rgb" / r["rgb"]).read_bytes()
            assert hashlib.sha256(blob).hexdigest() == hashes["rgb/" + r["rgb"]]
            self.colors.append(decode(blob))
        self.cameras = [Camera.from_row(r) for r in self.rows["train"]]
        ply = PlyData.read(self.data / "points3d.ply")["vertex"].data
        cloud = np.stack([ply[k] for k in "xyz"], axis=-1)
        self.geom = Transport(self.cameras, self.colors, cloud)
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.flow.setFinestScale(0)
        self.native = {}
        if load_native_train:
            for m in FAMILIES:
                self.native[m] = unpack(ART / scene / m / "base/train_rgb.zip", len(self.cameras))

    def refs(self, query):
        motion = self.geom.forward(query)
        assert all(abs(self.cameras[i].t - query.t) > 1e-8 for i in motion.indices)
        ids = motion.indices
        if len(ids) == 1:
            plain = self.colors[ids[0]].astype("f4")
            simple = plain
        else:
            a, b = [self.colors[i].astype("f4") for i in ids]
            u = (query.t - self.cameras[ids[0]].t) / (self.cameras[ids[1]].t - self.cameras[ids[0]].t)
            plain = interpolate(a / 255, b / 255, u) * 255
            simple = (1 - u) * a + u * b
        common = [motion.reference, plain, simple]
        gates = contexts(plain, simple, motion)
        projected, z = project(self.geom.cloud, query, self.geom.center)
        chosen = self.geom.observations(query, projected, (z > .2) & self.geom.inside(projected))
        worst_shift = max(c[2] for c in chosen)
        pose_conf = 1 / (1 + (max(0., worst_shift - 8) / 20)**2)
        return common, gates, motion.indices, pose_conf

    def options(self, common, native=None):
        if native is None:
            return [bands(c) for c in common]
        # A frozen, synthetic RGB can supply subpixel spatial alignment, even when its fine texture is missing.
        source = common[1]
        a, b = gray(native), gray(source)
        nf, fn = self.flow.calc(a, b, None), self.flow.calc(b, a, None)
        landing = self.geom.grid + nf
        error = length(nf + warp(fn, landing))
        distance = length(nf)
        reliability = self.geom.inside(landing) / (1 + (error / 1.5)**2) / (1 + (distance / 5)**2)
        guided = warp(source, self.geom.grid + (reliability[..., None] * nf).astype("f4"))
        return [bands(c) for c in (*common, guided, native)]


def designs(options):
    for b in range(3):
        x = np.stack([v[b] for v in options], axis=-1)
        if b > 0:
            # A zero band permits denoising; a bounded envelope permits compensation for interpolation blur.
            x = np.concatenate((1.35 * x, np.zeros_like(x[..., :1])), axis=-1)
        yield x


def fit_simplex(gram):
    n = len(gram) - 1
    xx, xy = gram[:n, :n], gram[:n, n]
    ridge = max(np.trace(xx) / n * 1e-5, 1e-8)
    xx = xx + np.eye(n) * ridge
    norm = max(np.trace(xx) / n, 1e-8)
    xx, xy = xx / norm, xy / norm
    result = minimize(lambda w: .5 * w @ xx @ w - w @ xy, np.full(n, 1 / n),
                      jac=lambda w: xx @ w - xy, bounds=[(0., 1.)] * n,
                      constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.,
                                    "jac": lambda w: np.ones_like(w)}], method="SLSQP",
                      options={"maxiter": 150, "ftol": 1e-11})
    if not result.success or not np.isclose(result.x.sum(), 1., atol=1e-5):
        raise ArithmeticError(f"Convex mixing fit failed: {result.message}")
    return result.x


def moments(options, gates, gt, mask, yy, xx):
    truth = bands(gt)
    results = []
    for b, design in enumerate(designs(options)):
        elements = np.concatenate((design, truth[b][..., None]), axis=-1)
        dim = elements.shape[-1]
        gram = np.zeros((2, NGROUPS, dim, dim), "f8")
        for dy, dx in ((0, 0), (0, 1), (1, 0)):
            base = elements[yy, xx]
            local = gates[yy, xx]
            darkedge = mask[yy, xx]
            if dx or dy:
                base = elements[yy + dy, xx + dx] - base
                local = .5 * (local + gates[yy + dy, xx + dx])
                darkedge = darkedge & mask[yy + dy, xx + dx]
                # Smooth-L1 reweighting around the candidate median estimates gradient reliability.
                err = abs(np.median(base[..., :-1], axis=-1) - base[..., -1]).mean(axis=1)
                local = local * (0.5 / np.sqrt(1 + (err / 4.)**2))[:, None]
            features = np.einsum("nci,ncj->nij", base, base).reshape(len(base), -1).astype("f8")
            for m, weights in enumerate((local, local * (1. + 8. * darkedge[:, None]))):
                gram[m] += (weights.T @ features).reshape(NGROUPS, dim, dim)
        results.append(gram)
    return results


def weights_for(fold_grams):
    weights, losses = {}, {}
    for model, per_fold in fold_grams.items():
        weights[model] = {mode: [] for mode in MODES}
        losses[model] = {mode: [] for mode in MODES}
        for entry in zip(*per_fold, strict=True):
            grams = np.stack(entry)
            total = grams.sum(axis=0)
            for m, mode in enumerate(MODES):
                fitted = [fit_simplex(g) for g in total[m]]
                weights[model][mode].append(np.asarray(fitted).tolist())
                held = 0.
                for fold in range(len(grams)):
                    for g, val in zip(total[m], grams[fold, m], strict=True):
                        coeff = np.r_[fit_simplex(g - val), -1.]
                        held += coeff @ val @ coeff
                losses[model][mode].append(float(held))
    return weights, losses


def apply(options, gates, weights, pose_conf, native=None):
    estimates = dict.fromkeys(weights, None)
    for b, x in enumerate(designs(options)):
        for mode, coeff in weights.items():
            mixtures = gates @ np.asarray(coeff[b], "f4")
            band = np.einsum("hwck,hwk->hwc", x, mixtures)
            if estimates[mode] is None:
                estimates[mode] = band
            else:
                estimates[mode] += band
    if native is not None:
        estimates = {k: native + pose_conf * (v - native) for k, v in estimates.items()}
    return {k: np.rint(v).clip(0, 255).astype("u1") for k, v in estimates.items()}
