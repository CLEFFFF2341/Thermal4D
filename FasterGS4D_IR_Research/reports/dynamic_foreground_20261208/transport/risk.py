"""Reference discrepancy and train-only reference error determine multiband blending with a native render."""
from copy import copy
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import lsq_linear

from bands import Bank, apply, bands, blur
import calibration
from experiment import ART, HERE, OUT, SCENES, Camera, read
from transport import Transport, warp

RISK = HERE / "risk_results"
DATA = OUT / "risk"
ALL_SCENES = (*SCENES, "PourHotWater")
FEATURES = ("intercept", "warped_lr_band_disagreement", "geometry_vs_image_flow", "motion_vs_unwarped",
            "reference_contrast", "poor_cycle_confidence", "bracketing_gap", "time_asymmetry", "viewpoint_shift", "brightness")


@contextmanager
def inputs(scene):
    if scene == "PourHotWater":
        from variants import bound
        with bound("pour0") as (spec, directory, work, _, _):
            yield Bank(scene), directory, calibration.ART
    else:
        yield Bank(scene), HERE, ART


class Capture(Transport):
    def forward(self, query):
        result = super().forward(query)
        self.motion = result
        return result


def physical(name):
    # The data protocol, not the estimator, subsamples equally within each physical camera.
    side = Path(name).stem.rsplit("_", 2)[0].rsplit("_", 1)[-1].lower()
    if side not in ("left", "right"):
        raise ValueError(f"Missing recorded physical camera in {name}")
    return side


def subset(full, stride, phase=0):
    cams = {}
    for i, row in enumerate(full.rows["train"]):
        cams.setdefault(physical(row["rgb"]), []).append(i)
    retained = sorted(i for rows in cams.values() for i in sorted(rows, key=lambda j: full.cameras[j].t)[phase::stride])
    s = copy(full)
    s.full_ids = retained
    s.colors = [full.colors[i] for i in retained]
    s.cameras = [full.cameras[i] for i in retained]
    s.geom = Capture(s.cameras, s.colors, full.geom.cloud)
    s.nominal_step = float(np.median(np.diff(np.unique([c.t for c in full.cameras]))))
    s.camera_names = [physical(r["rgb"]) for r in full.rows["train"]]
    return s


def energy(x, level):
    a = x * x
    e = a.mean(axis=2)
    if level:
        dx = np.diff(x, axis=1, append=x[:, -1:])
        dy = np.diff(x, axis=0, append=x[-1:])
        e += .25 * ((dx * dx).mean(axis=2) + (dy * dy).mean(axis=2))
    return blur(e, 2.)


def reference_frame(bank, query, ref_weights):
    common, gates, refs, pose_conf = bank.refs(query)
    ref = apply(bank.options(common), gates, {"ir": ref_weights}, pose_conf)["ir"].astype("f4")
    motion = bank.geom.motion
    observations = [warp(bank.colors[i], m).astype("f4") for i, m in zip(refs, motion.maps, strict=True)]
    durations = np.array([abs(query.t - bank.cameras[i].t) / bank.nominal_step for i in refs])
    if len(refs) == 2:
        disagreement = observations[0] - observations[1]
        gap = np.sqrt(np.prod(durations))
        asymmetry = abs(durations[0] - durations[1]) / durations.sum()
    else:
        disagreement = np.zeros_like(ref)
        gap, asymmetry = 2 * durations[0], 1.
    parts = [bands(x) for x in (disagreement, common[0] - common[1], common[1] - common[2], ref)]
    confidence = blur(motion.confidence[..., 0], 2)
    light = blur(cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY), 2) / 255
    static = (np.ones_like(light), -np.log(np.maximum(confidence, .03)),
              np.full_like(light, np.log1p(gap**2)), np.full_like(light, asymmetry),
              np.full_like(light, -np.log(max(pose_conf, .01))), light)
    features = []
    for b in range(3):
        r = parts[3][b]
        detail = r - blur(r, 2.) if b == 0 else r
        features.append(np.stack((static[0], np.log1p(energy(parts[0][b], b) * .25),
                         np.log1p(energy(parts[1][b], b)), np.log1p(energy(parts[2][b], b)),
                         np.log1p(energy(detail, b)), *static[1:]), axis=-1))
    info = {"source_indices": [int(bank.full_ids[i]) for i in refs], "absolute_steps": durations.tolist(),
            "gap": float(gap), "mean_cycle_view_photo_confidence": float(confidence.mean()), "pose_conf": float(pose_conf)}
    return common, gates, parts[3], features, info


def train_risk(blocks):
    fitted = []
    for level in range(3):
        x = np.vstack([pair[0][level] for pair in blocks]).astype("f8")
        y = np.concatenate([pair[1][level] for pair in blocks]).astype("f8")
        mu, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-3)
        mu[0], scale[0] = 0., 1.
        z = (x - mu) / scale
        yy = np.log1p(y)
        ridge = np.eye(z.shape[1]) * np.sqrt(.002 * len(z))
        ridge[0, 0] = 0.
        # Larger disagreement, worse confidence, and longer time or viewpoint separation increase uncertainty.
        lower = np.full(z.shape[1], -np.inf)
        lower[[1, 2, 3, 5, 6, 8]] = 0.
        sol = lsq_linear(np.vstack((z, ridge)), np.r_[yy, np.zeros(len(ridge))],
                         bounds=(lower, np.full(len(lower), np.inf)))
        if not sol.success:
            raise ArithmeticError(sol.message)
        pred = np.expm1(np.clip(z @ sol.x, 0, 14))
        # Match typical local variance; the 99th-percentile cap prevents single occlusions from scaling a whole scene.
        ceiling = np.quantile(y, .99)
        adjustment = np.minimum(y, ceiling).mean() / max(np.minimum(pred, ceiling).mean(), 1e-6)
        floor = float(np.quantile(y, .10))
        fitted.append({"mean": mu.tolist(), "scale": scale.tolist(), "weights": sol.x.tolist(),
                       "variance_scale": float(adjustment), "conservative_noise_floor": floor,
                       "sampled_band_error_mean": float(y.mean())})
    return fitted


def estimate(features, parameters):
    result = []
    for x, p in zip(features, parameters, strict=True):
        scale = np.array(p["scale"], "f4")
        weight = np.array(p["weights"], "f4") / scale
        offset = np.dot(np.array(p["mean"], "f4"), weight)
        estimated = p["variance_scale"] * np.expm1(np.clip(x @ weight - offset, 0, 14))
        result.append(np.maximum(.15 * estimated, estimated - p["conservative_noise_floor"]))
    return result


def combine(ref_bands, other, variance, pose_conf):
    output = np.zeros_like(other, dtype="f4")
    for b, (r, o, v) in enumerate(zip(ref_bands, bands(other), variance, strict=True)):
        disagreement = energy(o - r, b)
        # Under independent, centered predictions the discrepancy energy is their sum of variances.
        trust_other = np.clip(v / np.maximum(disagreement, .25), 0, 1)
        trust_ref = pose_conf * blur(1 - trust_other, 1)
        output += o + trust_ref[..., None] * (r - o)
    return np.rint(output).clip(0, 255).astype("u1")
