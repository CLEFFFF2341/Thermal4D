"""Synthetic float64 algebra only: no Torch, checkpoint, images, or training.

Checks a native raw-scale clone/split counterexample and representability of
conditional-spatial covariance refinement with unchanged temporal variance/velocity.
This is not a numerical acceptance gate for a proposed training implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '2'
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE64 = 1e-12  # Fixed before this synthetic calculation; not an image gate.
NATIVE_SPLIT_SCALE = .625


def rotations(left, right):
    """Same signs/order as FasterGS4D.utils left/right isoclinic functions."""
    left, right = np.asarray(left, np.float64), np.asarray(right, np.float64)
    a, b, c, d = left / np.linalg.norm(left)
    p, q, r, s = right / np.linalg.norm(right)
    L = np.array([[a, -b, -c, -d], [b, a, -d, c],
                  [c, d, a, -b], [d, -c, b, a]])
    R = np.array([[p, -q, -r, -s], [q, p, s, -r],
                  [r, -s, p, q], [s, r, -q, p]])
    return L @ R


def covariance(rotation, scales):
    return (rotation * np.square(scales)[None, :]) @ rotation.T


def conditional(sigma):
    b = float(sigma[3, 3])
    v = sigma[:3, 3] / b
    Q = sigma[:3, :3] - b * np.outer(v, v)
    return b, v, Q


def relative_error(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def encode_spd(sigma):
    """Construct SO(4)+positive scales, then recover two unit quaternions.

    Bilinear isoclinic basis B_ij=L(e_i)R(e_j) has <B_ij,B_kl>=4 delta.
    Its coefficients for an SO(4) matrix form outer(q_left,q_right), obtained
    by SVD. Signs are arbitrary jointly; no persistent Adam state is transported.
    """
    eigenvalues, rotation = np.linalg.eigh(sigma)
    assert np.all(eigenvalues > 0)
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    basis = np.array([[rotations(np.eye(4)[i], np.eye(4)[j])
                       for j in range(4)] for i in range(4)])
    flattened = basis.reshape(16, 16)
    assert np.max(np.abs(flattened @ flattened.T - 4 * np.eye(16))) == 0
    associate = np.einsum('ijab,ab->ij', basis, rotation) / 4
    u, singular, vh = np.linalg.svd(associate)
    left, right = u[:, 0], vh[0, :]
    rebuilt_rotation = rotations(left, right)
    raw_log_scales = .5 * np.log(eigenvalues)
    rebuilt = covariance(rebuilt_rotation, np.exp(raw_log_scales))
    errors = {'rotation_relative_error': relative_error(rebuilt_rotation, rotation),
              'covariance_relative_error': relative_error(rebuilt, sigma),
              'associate_tail_singular_max': float(singular[1:].max()),
              'rotation_determinant': float(np.linalg.det(rebuilt_rotation))}
    assert errors['rotation_relative_error'] <= TOLERANCE64
    assert errors['covariance_relative_error'] <= TOLERANCE64
    assert errors['associate_tail_singular_max'] <= TOLERANCE64
    return {'left_quaternion': left.tolist(), 'right_quaternion': right.tolist(),
            'raw_log_scales': raw_log_scales.tolist(), 'errors': errors}, rebuilt


def run():
    # tau is the existing .01*camera_extent threshold expressed in normalized
    # units. Choosing tau=1 is a unit convention, not a new training threshold.
    tau = 1.
    ra = rotations((1, 0, 0, 0), (1, 0, 0, 0))
    rb = rotations((0, 1, 0, 0), (0, 0, 1, 0))
    sa, sb = np.array([.5, .5, .5, 2.]), np.array([2., .5, .5, .5])
    sigma_a, sigma_b = covariance(ra, sa), covariance(rb, sb)
    assert np.array_equal(sigma_a, sigma_b)
    branch = lambda s: 'clone' if max(s[:3]) <= tau else 'split'
    assert branch(sa) != branch(sb)
    counterexample = {'scope': 'Same covariance/mean/opacity/appearance, assuming density score already passes',
        'tau_normalized_units': tau, 'scales_A': sa.tolist(), 'scales_B': sb.tolist(),
        'rotation_B': rb.tolist(), 'sigma_A': sigma_a.tolist(), 'sigma_B': sigma_b.tolist(),
        'max_abs_covariance_difference': float(np.max(np.abs(sigma_a - sigma_b))),
        'Q': conditional(sigma_a)[2].tolist(), 'native_branch_A': branch(sa), 'native_branch_B': branch(sb)}

    parent = covariance(rotations((1, 2, 3, 4), (4, -1, 2, -3)), np.array([.04, .08, .12, .30]))
    b, v, Q = conditional(parent)
    Q_child = NATIVE_SPLIT_SCALE ** 2 * Q
    child = np.empty((4, 4))
    child[:3, :3] = Q_child + b * np.outer(v, v)
    child[:3, 3] = child[3, :3] = b * v
    child[3, 3] = b
    encoded, reconstructed = encode_spd(child)
    b_after, v_after, Q_after = conditional(reconstructed)
    preservation = {'b_relative_error': abs(b_after - b) / b,
                    'v_relative_error': relative_error(v_after, v),
                    'Q_relative_error': relative_error(Q_after, Q_child)}
    assert all(error <= TOLERANCE64 for error in preservation.values())
    native_b, native_v, native_Q = conditional(parent * NATIVE_SPLIT_SCALE ** 2)
    assert abs(native_b / b - .390625) <= TOLERANCE64
    assert relative_error(native_v, v) <= TOLERANCE64
    assert relative_error(native_Q, Q_child) <= TOLERANCE64
    paths = [Path(__file__).resolve(), ROOT / 'src/Methods/FasterGS4D/Model.py',
             ROOT / 'src/Methods/FasterGS4D/utils.py', ROOT / 'src/Methods/FasterGS4D/Trainer.py',
             ROOT / 'src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend/rasterization/include/kernels_forward.cuh']
    assert 'torch' not in sys.modules
    return {'schema': 'topology.synthetic_cpu_algebra.v1', 'all_assertions_passed': True,
        'scope': 'Synthetic algebra, not an actual model diagnostic or evidence of IR/RGB benefit',
        'checkpoint_or_images_loaded': False, 'torch_imported': False, 'gpu_used': False,
        'numpy_version': np.__version__, 'dtype': 'float64', 'tolerance64': TOLERANCE64,
        'raw_scale_counterexample': counterexample,
        'conditional_spatial_refinement': {'native_scale_factor_used': NATIVE_SPLIT_SCALE,
          'parent_sigma': parent.tolist(), 'child_sigma_target': child.tolist(), 'parent_b': b,
          'parent_v': v.tolist(), 'parent_Q': Q.tolist(), 'child_Q_target': Q_child.tolist(),
          'encoded_child': encoded, 'reconstruction_preservation_errors': preservation,
          'native_full4d_temporal_variance_ratio': native_b / b,
          'conditional_spatial_temporal_variance_ratio': b_after / b,
          'mean_rule_analyzed_not_applied': 'Keep mu_t; offset only mu_x; each child retains slope v',
          'limits': ['Representable covariance, not bitwise float32 CUDA equivalence.',
             'Two child alpha-composited Gaussians do not exactly preserve parent imagery or mass.',
             'Copied SH/DC and zero child moments with inherited integer step require separate lifecycle validation.',
             'No density ranking, candidate choice, split sampling, optimizer step, or training implementation was executed.']},
        'input_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Refusing to overwrite evidence')
    result = run()
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({'all_assertions_passed': True, 'torch_imported': False,
        'out': str(args.out.resolve()), 'counterexample_branches': [result['raw_scale_counterexample'][key]
          for key in ('native_branch_A', 'native_branch_B')],
        'reconstruction_errors': result['conditional_spatial_refinement']['reconstruction_preservation_errors']}))
