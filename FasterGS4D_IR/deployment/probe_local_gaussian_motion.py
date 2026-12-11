"""Optimization-only compressibility probe of frozen 4D Gaussian trajectories.

Neighbor targets are withheld from local fits. This is a teacher representation
diagnostic, not ground-truth scene flow or a reconstruction intervention.
"""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import Framework
from Methods.FasterGS4D.utils import build_4d_rotation

MODELS = ['stationary', 'translation', 'rigid', 'affine']
STRATA = ['static_lit', 'static_dark', 'moving_lit', 'moving_dark']
WORLD = np.array([[1., 0., 0., 0.], [0., 0., -1., 0.],
                  [0., 1., 0., 0.], [0., 0., 0., 1.]])
CAMERA = np.diag([1., -1., -1., 1.])


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def projection(points, w2c, metadata):
    camera = points @ w2c[:3, :3].T + w2c[:3, 3]
    depth = camera[:, 2]
    xy = camera[:, :2] / np.maximum(depth[:, None], 1e-12)
    xy = xy * [metadata['fl_x'], metadata['fl_y']] + [metadata['cx'], metadata['cy']]
    valid = (depth > .001) & (depth < 100.) & np.isfinite(xy).all(1)
    inside = valid & (xy >= 0).all(1) & (xy < [metadata['w'], metadata['h']]).all(1)
    return xy, valid, inside


def local_fits(x, y, weight, query):
    """Weighted least squares; row-vector transforms, affine fitted in local units."""
    weight = weight / weight.sum()
    cx = weight @ x
    cy = weight @ y
    xx, yy = x - cx, y - cy
    u, _, vh = np.linalg.svd(xx.T @ (weight[:, None] * yy))
    correction = np.diag([1., 1., np.linalg.det(u @ vh)])
    rotation = u @ correction @ vh
    assert abs(np.linalg.det(rotation) - 1.) < 1e-10
    prediction = [query.copy(), query + cy - cx, (query - cx) @ rotation + cy]
    radius = float(np.sqrt(np.sum(weight[:, None] * xx**2)))
    design = np.c_[xx / max(radius, 1e-15), np.ones(len(xx))]
    weighted = design * np.sqrt(weight[:, None])
    coef, _, rank, singular = np.linalg.lstsq(weighted, yy * np.sqrt(weight[:, None]), rcond=1e-8)
    affine_valid = rank == 4 and radius > 1e-15
    affine = np.c_[(query - cx) / max(radius, 1e-15), np.ones(len(query))] @ coef + cy
    prediction.append(affine if affine_valid else np.full_like(query, np.nan))
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else None
    return prediction, radius, affine_valid, condition


def self_check():
    rng = np.random.default_rng(1892)
    x = rng.normal(size=(48, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q[:, 0] *= np.linalg.det(q)
    shift = np.array([.3, -.2, .7])
    weight = rng.uniform(.1, 1., 32)
    rigid_y = x @ q + shift
    affine_matrix = np.array([[1.2, .2, .1], [0., .7, .1], [.2, .3, 1.1]])
    affine_y = x @ affine_matrix + shift
    rigid_errors, affine_errors, unit_errors = [], [], []
    reference = None
    for unit in [.1, 1., 10.]:
        pred, _, valid, _ = local_fits(x[:32] * unit, rigid_y[:32] * unit, weight, x[32:] * unit)
        rigid_errors.append(float(np.max(np.abs(pred[2] / unit - rigid_y[32:]))))
        assert valid
        if reference is None:
            reference = [v / unit for v in pred]
        unit_errors.append(max(float(np.max(np.abs(v / unit - r))) for v, r in zip(pred, reference)))
        pred, _, valid, _ = local_fits(x[:32] * unit, affine_y[:32] * unit, weight, x[32:] * unit)
        assert valid
        affine_errors.append(float(np.max(np.abs(pred[3] / unit - affine_y[32:]))))
    planar = x.copy(); planar[:, 2] = 0
    _, _, planar_valid, _ = local_fits(planar[:32], planar[:32] + shift, weight, planar[32:])
    assert not planar_valid
    assert max(rigid_errors + affine_errors + unit_errors) < 1e-11
    return dict(rigid_held_neighbor_max_errors=rigid_errors,
                affine_held_neighbor_max_errors=affine_errors,
                units=[.1, 1., 10.], unit_equivariance_max_errors=unit_errors,
                rank_deficient_affine_rejected=True)


@torch.no_grad()
def trajectory_parameters(gs):
    velocity, sigma, covariance_checks = [], [], []
    for begin in range(0, len(gs.spatial_means), 50000):
        sl = slice(begin, begin + 50000)
        left = gs.raw_left_isoclinic_rotations[sl].double()
        right = gs.raw_right_isoclinic_rotations[sl].double()
        assert (left.square().sum(1) >= 1e-8).all() and (right.square().sum(1) >= 1e-8).all()
        rot = build_4d_rotation(left, right)
        variance = torch.cat([gs.raw_spatial_scales[sl], gs.raw_temporal_scales[sl]], 1).double().mul(2).exp()
        cross = (rot * (variance * rot[:, 3])[:, None, :]).sum(-1)
        assert (cross[:, 3] > 0).all() and torch.isfinite(cross).all()
        velocity.append((cross[:, :3] / cross[:, 3:]).numpy())
        sigma.append(cross[:, 3].sqrt().numpy())
        covariance = rot[:64] @ torch.diag_embed(variance[:64]) @ rot[:64].transpose(1, 2)
        covariance_checks.append(float((covariance[:, :, 3] - cross[:64]).abs().max()))
    xyz = gs.spatial_means.detach().double().numpy().copy()
    mu = gs.temporal_means[:, 0].detach().double().numpy().copy()
    alpha = gs.raw_opacities[:, 0].detach().double().sigmoid().numpy().copy()
    v, sigma = np.concatenate(velocity), np.concatenate(sigma)
    assert all(np.isfinite(a).all() for a in [xyz, mu, alpha, v, sigma])
    return xyz, mu, alpha, v, sigma, max(covariance_checks)


def summarize(errors, motion, valid3d, indices):
    selected = errors[indices]
    selected3d = valid3d[indices]
    if not len(selected):
        return dict(patches=0)
    baseline = selected[:, 0]
    result = dict(patches=len(selected), held_observations=int(baseline.size),
                  patch_median_teacher_motion_px=float(np.median(np.median(motion[indices], axis=1))), models={})
    for k, name in enumerate(MODELS):
        good = np.isfinite(selected[:, k]) & np.isfinite(baseline)
        difference = np.where(good, selected[:, k] - baseline, np.nan)
        full = good.all(1)
        result['models'][name] = dict(
            valid_observation_fraction=float(good.mean()),
            complete_patches=int(full.sum()),
            held_median_px=float(np.median(selected[:, k][good])) if good.any() else None,
            held_p90_px=float(np.quantile(selected[:, k][good], .9)) if good.any() else None,
            paired_baseline_median_px=float(np.median(baseline[good])) if good.any() else None,
            patch_median_error_px=float(np.median(np.median(selected[full, k], axis=1))) if full.any() else None,
            patch_median_error_minus_stationary_px=float(np.median(np.median(difference[full], axis=1))) if full.any() else None,
            fraction_complete_patches_improved=float(np.mean(np.mean(difference[full], axis=1) < 0)) if full.any() else None,
            normalized_3d_median=float(np.nanmedian(selected3d[:, k])) if np.isfinite(selected3d[:, k]).any() else None)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); sys.argv = [sys.argv[0]]
    args.out.mkdir(parents=True, exist_ok=False)
    math_checks = self_check()
    metadata_path = ROOT / 'dataset/dtg_prepared/HairDryerDark/transforms_train.json'
    metadata = json.loads(metadata_path.read_text())
    frames = metadata['frames']
    source_protocol = json.loads((args.run / 'protocol.json').read_text())
    complete = json.loads((args.run / 'complete.json').read_text())
    allowed = set(source_protocol['training_indices'])
    assert complete['completed_steps'] == 30000 and len(allowed) == 640
    assert not source_protocol['official_test_used']
    anchors = [64 * b + 4 + rig for b in range(12) for rig in [0, 1]]
    gaps = [2, 8, 16]
    assert all(i in allowed and i + gap in allowed for i in anchors for gap in gaps)
    protocol = dict(status='running', run=str(args.run), completed_teacher_steps=30000,
        source_sha256=sha(Path(__file__)), checkpoint_sha256=sha(args.run / 'prefix.train'),
        metadata_sha256=sha(metadata_path), source_protocol_sha256=sha(args.run / 'protocol.json'),
        official_test_or_main_validation_images_used=False, training_modified=False,
        anchors=anchors, gaps=gaps, neighbors=32, fitted_neighbors=24, held_neighbors=8,
        centers_per_nonempty_stratum=16, models=MODELS, strata=STRATA,
        seed=118392, temporal_support='At both endpoints: marginal >= .05 and marginal*alpha >= 1/255.',
        projection='Both times projected into the fixed source camera, with the dataset world/camera basis conversions. Half-integer pixel centers; GT lookup floor(xy).',
        selection='Source and destination teacher centers in source camera frustum. Uniform random centers within four source-dark (luminance <=16/255) x teacher-motion (>1 px) strata. Exclude center; 32 spatial neighbors; randomly withhold 8 targets.',
        fitting='Least squares weighted by minimum temporal opacity at the two endpoints. Proper Kabsch rotation, and scale-normalized full affine with rcond=1e-8; affine rank<4 is invalid.',
        caveats='Teacher motion/depth are not ground truth. No transmittance or visibility test. Co-active endpoint filtering favors persistent primitives, especially for larger gaps. Stratified centers are not a uniform image/scene sample. Neighborhoods/frames overlap. Target values at both optimization times fit each motion; this is spatial prediction to held neighbors, not prediction at unseen times. No IR signal is evaluated by this probe.',
        math_checks=math_checks)
    (args.out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    torch.set_num_threads(2)
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml', require_custom_config=True)
    trainer = torch.load(args.run / 'prefix.train', map_location='cpu', weights_only=False)
    assert trainer.model.num_iterations_trained == 30000
    xyz, mu, alpha, velocity, sigma, covariance_check = trajectory_parameters(trainer.model.gaussians)
    del trainer; gc.collect()
    rng = np.random.default_rng(protocol['seed'])
    rows, errors, spatial_errors, motions, pair_rows, fit_errors = [], [], [], [], [], []
    data_root = metadata_path.parent
    for i in anchors:
        assert not 24 <= round(frames[i]['time'] * 735) % 64 < 32
        assert abs(frames[i]['time'] - i / 735) < 1e-7
        image_path = data_root / (frames[i]['file_path'] + '.png')
        rgb = np.asarray(Image.open(image_path).convert('RGB'), dtype=np.float64)
        assert rgb.shape == (metadata['h'], metadata['w'], 3)
        luminance = rgb @ np.array([.2126, .7152, .0722])
        w2c = np.linalg.inv(WORLD @ np.array(frames[i]['transform_matrix']) @ CAMERA)
        t0 = frames[i]['time']
        m0 = np.exp(-.5 * ((t0 - mu) / sigma)**2)
        active0 = (m0 >= .05) & (m0 * alpha >= 1 / 255)
        for gap in gaps:
            j = i + gap; assert j in allowed
            t1 = frames[j]['time']
            m1 = np.exp(-.5 * ((t1 - mu) / sigma)**2)
            active1 = (m1 >= .05) & (m1 * alpha >= 1 / 255)
            ids = np.flatnonzero(active0 & active1)
            x = xyz[ids] + velocity[ids] * (t0 - mu[ids])[:, None]
            y = xyz[ids] + velocity[ids] * (t1 - mu[ids])[:, None]
            p0, _, inside0 = projection(x, w2c, metadata)
            p1, _, inside1 = projection(y, w2c, metadata)
            keep = inside0 & inside1
            ids, x, y, p0, p1 = ids[keep], x[keep], y[keep], p0[keep], p1[keep]
            pair = dict(first=i, second=j, gap=gap, rig=i % 2,
                active_at_source=int(active0.sum()), active_at_target=int(active1.sum()),
                coactive_before_frustum=int((active0 & active1).sum()), coactive_in_source_frustum=len(ids),
                strata_candidate_counts={}, patches=0)
            if len(ids) < 33:
                pair_rows.append(pair); continue
            pixel = np.floor(p0).astype(int)
            dark = luminance[pixel[:, 1], pixel[:, 0]] <= 16
            movement = np.linalg.norm(p1 - p0, axis=1)
            label = (movement > 1).astype(int) * 2 + dark.astype(int)
            tree = cKDTree(x)
            for stratum, name in enumerate(STRATA):
                pool = np.flatnonzero(label == stratum)
                pair['strata_candidate_counts'][name] = len(pool)
                centers = rng.choice(pool, min(16, len(pool)), replace=False)
                for center in centers:
                    _, nn = tree.query(x[center], k=33, workers=1)
                    nn = nn[nn != center][:32]
                    assert len(nn) == 32 and len(np.unique(nn)) == 32
                    permutation = rng.permutation(32)
                    fit, held = nn[permutation[:24]], nn[permutation[24:]]
                    weight = alpha[ids[fit]] * np.minimum(m0[ids[fit]], m1[ids[fit]])
                    query = np.concatenate([x[held], x[fit]])
                    pred, radius, affine_valid, condition = local_fits(x[fit], y[fit], weight, query)
                    target_xy, _, _ = projection(y[held], w2c, metadata)
                    held_error = np.full((4, 8), np.nan)
                    normalized_error = np.full((4, 8), np.nan)
                    fitted_error = np.full(4, np.nan)
                    for k, estimate in enumerate(pred):
                        if not np.isfinite(estimate).all():
                            continue
                        pred_xy, valid, _ = projection(estimate[:8], w2c, metadata)
                        held_error[k, valid] = np.linalg.norm(pred_xy[valid] - target_xy[valid], axis=1)
                        normalized_error[k] = np.linalg.norm(estimate[:8] - y[held], axis=1) / max(radius, 1e-15)
                        fit_xy, fit_valid, _ = projection(estimate[8:], w2c, metadata)
                        truth_xy, _, _ = projection(y[fit], w2c, metadata)
                        if fit_valid.all():
                            fitted_error[k] = np.median(np.linalg.norm(fit_xy - truth_xy, axis=1))
                    assert np.isfinite(held_error[0]).all()
                    rows.append([i, j, gap, i % 2, stratum, int(ids[center]), radius,
                                 float(np.max(np.linalg.norm(x[nn] - x[center], axis=1))),
                                 float(movement[center]), int(affine_valid), condition or np.inf])
                    errors.append(held_error); spatial_errors.append(normalized_error)
                    motions.append(movement[held]); fit_errors.append(fitted_error)
                    pair['patches'] += 1
            pair_rows.append(pair)
        print(json.dumps(dict(anchor=i, pairs=len(pair_rows), patches=len(rows))), flush=True)
    records, errors, spatial_errors, motions, fit_errors = map(np.asarray, [rows, errors, spatial_errors, motions, fit_errors])
    columns = ['source', 'target', 'gap', 'rig', 'stratum', 'center_gaussian_id', 'weighted_fit_radius',
               'max_neighbor_radius', 'center_teacher_motion_px', 'affine_valid', 'affine_condition']
    archive = args.out / 'patches.npz'
    np.savez_compressed(archive, records=records, held_errors_px=errors,
        held_errors_normalized_3d=spatial_errors, held_teacher_motion_px=motions,
        fitted_median_errors_px=fit_errors, columns=np.array(columns), models=np.array(MODELS), strata=np.array(STRATA))
    summary = {}
    for gap in gaps:
        summary[str(gap)] = {name: summarize(errors, motions, spatial_errors,
            (records[:, 2] == gap) & (records[:, 4] == k)) for k, name in enumerate(STRATA)}
    protocol['status'] = 'complete'
    protocol['covariance_column_identity_max_error'] = covariance_check
    protocol['archive_sha256'] = sha(archive)
    protocol['gaussians'] = len(xyz)
    protocol['patches'] = len(rows)
    (args.out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    (args.out / 'results.json').write_text(json.dumps(dict(summary=summary, pairs=pair_rows), indent=2))
    print(json.dumps(dict(complete=True, patches=len(rows), archive_bytes=archive.stat().st_size,
                         covariance_column_identity_max_error=covariance_check)), flush=True)
    Framework.teardown()


if __name__ == '__main__':
    main()
