"""Protocol 09: passive CPU shape audit; synthetic by default, never training.

--prepare hashes only (no Torch or checkpoint deserialization).
--run consumes frozen metadata, reads all four fixed recoveries, and writes compact
per-snapshot results plus original float32 density arrays. No image/quality reads.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
READER = SELF.with_name('passive_recovery_reader.py')
PROTOCOL = ROOT / 'reports/PROTOCOL_09_CONDITIONAL_SHAPE_AUDIT.md'
UTILS = ROOT / 'src/Methods/FasterGS4D/utils.py'
RUNS = ('val_rgb_s1', 'val_ir_s1')
STEPS = (5000, 10000)
BLOCK = 32768
PERCENTILES = (0, 1, 5, 25, 50, 75, 95, 99, 100)
STAT_NAMES = ('r_raw', 'r_Q', 'sqrt_b', 'speed_times_sqrt_b', 'r_Q_over_r_raw')
GEOMETRY_SHAPES = {'_spatial_means': 3, '_temporal_means': 1, '_opacities': 1,
                   '_spatial_scales': 3, '_temporal_scales': 1,
                   '_left_isoclinic_rotations': 4, '_right_isoclinic_rotations': 4}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def bindings(paths):
    return {str(p.resolve()): sha256(p) for p in sorted(set(map(Path, paths)))}


def differences(expected):
    result = {}
    for name, old in expected.items():
        new = sha256(name) if Path(name).is_file() else None
        if old != new:
            result[name] = {'expected': old, 'actual': new}
    return result


def cpu_libraries():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '2'
    if os.name == 'nt':
        # Keep handle alive; do not alter import paths to the research project.
        cpu_libraries.dll = os.add_dll_directory(str(Path(sys.prefix) / 'Library/bin'))
    import torch
    import numpy as np
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert_cpu(torch)
    return torch, np


def assert_cpu(torch):
    assert not torch.cuda.is_initialized(), 'CUDA was initialized'
    forbidden = [name for name in sys.modules if name == 'Framework' or
                 name.startswith(('Methods.', 'FasterGS4DCudaBackend', 'FusedAdam'))]
    assert not forbidden, forbidden


def rotation_function(torch):
    names = ('quaternion_to_left_isoclinic', 'quaternion_to_right_isoclinic', 'build_4d_rotation')
    tree = ast.parse(UTILS.read_text(encoding='utf-8'))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names) and len(nodes) == 3
    assert all(not n.decorator_list for n in nodes)
    ns = {'torch': torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(UTILS), 'exec'), ns)
    return ns['build_4d_rotation']


def quantiles(values, np):
    values = np.asarray(values, dtype=np.float64)
    assert np.isfinite(values).all()
    return {'count': int(values.size), 'method': 'linear',
            'values': dict(zip(('min', 'p01', 'p05', 'p25', 'p50', 'p75', 'p95', 'p99', 'max'),
                               np.percentile(values, PERCENTILES, method='linear').tolist()))
            if values.size else {k: None for k in ('min', 'p01', 'p05', 'p25', 'p50', 'p75', 'p95', 'p99', 'max')}}


def four_cells(raw_true, q_true, mask, np):
    return {'denominator': int(mask.sum()),
            'raw_false_Q_false': int((mask & ~raw_true & ~q_true).sum()),
            'raw_false_Q_true': int((mask & ~raw_true & q_true).sum()),
            'raw_true_Q_false': int((mask & raw_true & ~q_true).sum()),
            'raw_true_Q_true': int((mask & raw_true & q_true).sum())}


def tie_bounds(strict, tied, slots, categories):
    """Exact cardinality bounds; no attempt to choose GPU topk tied identities."""
    t = int(tied.sum())
    assert 0 <= slots <= t
    result = {}
    for name, category in categories.items():
        fixed = int((strict & category).sum())
        n = int((tied & category).sum())
        result[name] = {'lower': fixed + max(0, slots - (t - n)),
                        'upper': fixed + min(slots, n),
                        'strict_count': fixed, 'tie_count': n}
    return result


def density_replay(density, threshold, cap, categories, torch, np):
    """Native float32 division and multiplication are deliberately both retained."""
    count, total = density[0], density[1]
    den = count.clamp_min(1.0)
    score = total / den
    div_pass = score >= threshold
    mul_pass = total >= threshold * den
    good = torch.isfinite(count) & torch.isfinite(total) & (count >= 0) & (total >= 0)
    score_np = score.numpy()
    div_np, mul_np = div_pass.numpy(), mul_pass.numpy()
    n, available = count.numel(), cap - count.numel()
    result = {'count_dtype': str(count.dtype), 'sum_dtype': str(total.dtype),
        'count_gt_zero': int((count > 0).sum()), 'count_zero_sum_positive': int(((count == 0) & (total > 0)).sum()),
        'nonfinite_count': int((~torch.isfinite(count)).sum()), 'nonfinite_sum': int((~torch.isfinite(total)).sum()),
        'negative_count': int((count < 0).sum()), 'negative_sum': int((total < 0).sum()),
        'original_threshold': threshold, 'threshold_float32': float(torch.tensor(threshold, dtype=torch.float32)),
        'score_definition': 'saved float32 sum / clamp_min(saved float32 count, 1)',
        'trainer_division_candidate_count': int(div_pass.sum()), 'model_multiplication_candidate_count': int(mul_pass.sum()),
        'division_vs_multiplication_disagreement_count': int((div_pass != mul_pass).sum()),
        'division_only': int((div_pass & ~mul_pass).sum()), 'multiplication_only': int((mul_pass & ~div_pass).sum()),
        'cap': cap, 'available_cap_minus_N': available, 'cap_already_full': available <= 0,
        'classification_scope': 'Readout at saved state only; not a continuation or actual GPU parent selection',
        'count_summary': quantiles(count[torch.isfinite(count)].numpy(), np),
        'sum_summary': quantiles(total[torch.isfinite(total)].numpy(), np),
        'score_summary': quantiles(score[torch.isfinite(score)].numpy(), np)}
    if not bool(good.all()):
        result.update(replay_status='not_defined_for_nonfinite_or_negative_density', cap_limited=None,
                      selected_parent_bounds=None)
        return result, (count > 0).numpy(), div_np
    qualified_categories = {k: v & mul_np for k, v in categories.items()}
    qualified_categories['all_model_qualified_parents'] = mul_np
    if available <= 0:
        strict, tied, slots = np.zeros(n, bool), np.zeros(n, bool), 0
        result.update(replay_status='cap_full_no_new_parents', cap_limited=bool(div_pass.any()),
                      cutoff=None, score_strictly_above_cutoff=0, score_equal_cutoff=0, slots_at_cutoff=0)
    elif int(div_pass.sum()) > available:
        # np.partition only determines the cutoff value; no tied indices are chosen.
        cutoff = np.partition(score_np, n - available)[n - available]
        strict, tied = score_np > cutoff, score_np == cutoff
        slots = available - int(strict.sum())
        result.update(replay_status='budget_truncated_tie_bounds_only', cap_limited=True,
                      cutoff=float(cutoff), score_strictly_above_cutoff=int(strict.sum()),
                      score_equal_cutoff=int(tied.sum()), slots_at_cutoff=slots)
    else:
        strict, tied, slots = mul_np.copy(), np.zeros(n, bool), 0
        result.update(replay_status='untruncated_original_multiplication_qualification', cap_limited=False,
                      cutoff=None, score_strictly_above_cutoff=None, score_equal_cutoff=None, slots_at_cutoff=None)
    result['selected_parent_bounds'] = tie_bounds(strict, tied, slots, qualified_categories)
    result['actual_final_gaussian_count_inferred'] = False
    result['limitations'] = ['Bounds precede clone/split/prune; pruning and new point states are not simulated.',
        'Saved statistics eligibility is not true visibility, pixel contribution, or ROI coverage.',
        'CPU float32 arithmetic is a source-formula readout, not a bitwise GPU topk replay.']
    return result, (count > 0).numpy(), div_np


def analyze_arrays(parameters, density, extent, percent_dense, threshold, cap, torch, np):
    n = parameters['_spatial_scales'].shape[0]
    assert n > 0 and math.isfinite(extent) and extent > 0 and percent_dense == .01
    assert math.isfinite(threshold) and threshold > 0 and isinstance(cap, int) and cap > 0
    for name, dim in GEOMETRY_SHAPES.items():
        p = parameters[name]
        assert p.device.type == 'cpu' and p.dtype == torch.float32 and tuple(p.shape) == (n, dim), (name, p.shape, p.dtype)
    assert density.device.type == 'cpu' and density.dtype == torch.float32 and tuple(density.shape) == (2, n)
    build_rotation = rotation_function(torch)
    arrays = {name: np.full(n, np.nan, dtype=np.float64) for name in STAT_NAMES}
    valid = np.zeros(n, bool)
    native_small, native_large = np.zeros(n, bool), np.zeros(n, bool)
    invalid = Counter()
    nonfinite_by_tensor = Counter()
    tau, prune_tau = percent_dense * extent, .1 * extent
    for start in range(0, n, BLOCK):
        stop = min(n, start + BLOCK)
        p = {key: parameters[key][start:stop].detach().double() for key in GEOMETRY_SHAPES}
        all_finite = torch.ones(stop-start, dtype=torch.bool)
        for key, value in p.items():
            finite = torch.isfinite(value).all(1)
            nonfinite_by_tensor[key] += int((~finite).sum())
            all_finite &= finite
        left, right = p['_left_isoclinic_rotations'], p['_right_isoclinic_rotations']
        ln, rn = left.square().sum(1), right.square().sum(1)
        rot_finite = torch.isfinite(ln) & torch.isfinite(rn)
        rot_ok = rot_finite & (ln >= 1e-8) & (rn >= 1e-8)
        invalid['rotation_nonfinite_norm'] += int((~rot_finite).sum())
        invalid['left_rotation_norm_below_native_1e_minus_8'] += int((torch.isfinite(ln) & (ln < 1e-8)).sum())
        invalid['right_rotation_norm_below_native_1e_minus_8'] += int((torch.isfinite(rn) & (rn < 1e-8)).sum())
        invalid['any_nonfinite_geometry_input'] += int((~all_finite).sum())
        native_max = parameters['_spatial_scales'][start:stop].detach().max(1).values
        native_small[start:stop] = (native_max <= math.log(tau)).numpy()
        native_large[start:stop] = (native_max > math.log(prune_tau)).numpy()
        eligible = all_finite & rot_ok
        local_ids = torch.where(eligible)[0]
        if not local_ids.numel():
            continue
        R = build_rotation(left[eligible], right[eligible])
        logs = torch.cat((p['_spatial_scales'][eligible], p['_temporal_scales'][eligible]), 1)
        variance = (2 * logs).exp()
        sigma = (R * variance[:, None, :]) @ R.transpose(1, 2)
        b, c = sigma[:, 3, 3], sigma[:, :3, 3]
        sigma_finite = torch.isfinite(sigma).all((1, 2))
        b_ok = torch.isfinite(b) & (b > 0)
        invalid['nonfinite_covariance'] += int((~sigma_finite).sum())
        invalid['finite_nonpositive_b'] += int((torch.isfinite(b) & (b <= 0)).sum())
        invalid['nonfinite_b'] += int((~torch.isfinite(b)).sum())
        safe = sigma_finite & b_ok
        local_ids, sigma, b, c, logs = local_ids[safe], sigma[safe], b[safe], c[safe], logs[safe]
        v = c / b[:, None]
        Q = sigma[:, :3, :3] - c[:, :, None] * c[:, None, :] / b[:, None, None]
        finite_vq = torch.isfinite(v).all(1) & torch.isfinite(Q).all((1, 2))
        invalid['nonfinite_Q_or_velocity'] += int((~finite_vq).sum())
        local_ids, Q, b, v, logs = local_ids[finite_vq], Q[finite_vq], b[finite_vq], v[finite_vq], logs[finite_vq]
        eigen = torch.linalg.eigvalsh(Q)
        positive = torch.isfinite(eigen).all(1) & (eigen[:, 0] > 0)
        invalid['nonfinite_Q_eigenvalues'] += int((~torch.isfinite(eigen).all(1)).sum())
        invalid['finite_nonpositive_Q'] += int((torch.isfinite(eigen).all(1) & (eigen[:, 0] <= 0)).sum())
        local_ids, eigen, b, v, logs = local_ids[positive], eigen[positive], b[positive], v[positive], logs[positive]
        raw = logs[:, :3].exp().max(1).values
        q_radius, t_radius = eigen[:, -1].sqrt(), b.sqrt()
        motion = torch.linalg.vector_norm(v, dim=1) * t_radius
        stat = torch.stack((raw, q_radius, t_radius, motion, q_radius / raw), 1)
        stats_ok = torch.isfinite(stat).all(1) & (raw > 0)
        invalid['nonfinite_or_nonpositive_derived_radius'] += int((~stats_ok).sum())
        ids = (local_ids[stats_ok] + start).numpy()
        valid[ids] = True
        for i, name in enumerate(STAT_NAMES):
            arrays[name][ids] = stat[stats_ok, i].numpy()
    invalid['union_invalid_points'] = int((~valid).sum())
    r_raw, r_q = arrays['r_raw'], arrays['r_Q']
    raw_small, q_small = r_raw <= tau, r_q <= tau
    raw_large, q_large = r_raw > prune_tau, r_q > prune_tau
    categories = {'exp64_raw_small_Q_large': valid & raw_small & ~q_small,
                  'exp64_raw_large_Q_small': valid & ~raw_small & q_small,
                  'native_log32_raw_small_Q_large': valid & native_small & ~q_small,
                  'native_log32_raw_large_Q_small': valid & ~native_small & q_small,
                  'invalid_geometry': ~valid}
    density_result, count_positive, score_pass = density_replay(density, threshold, cap, categories, torch, np)
    subsets = {'all_valid_points': valid, 'valid_with_saved_count_gt_zero': valid & count_positive,
               'valid_passing_original_score_threshold': valid & score_pass}
    classification = {}
    for name, mask in subsets.items():
        classification[name] = {
            'clone_split_exp64': four_cells(raw_small, q_small, mask, np),
            'oversize_exp64': four_cells(raw_large, q_large, mask, np),
            'native_log32_small_vs_exp64_raw_disagreements': int((mask & (native_small != raw_small)).sum()),
            'native_log32_oversize_vs_exp64_raw_disagreements': int((mask & (native_large != raw_large)).sum())}
    return {'N': n, 'valid_points': int(valid.sum()), 'invalid_counts_overlap': dict(invalid),
            'nonfinite_geometry_input_point_counts': dict(nonfinite_by_tensor),
            'valid_definition': 'All 7 geometry inputs finite, both quaternion norms squared >= existing 1e-8; finite Sigma/b/v/Q, b>0, Q positive definite, all five derived statistics finite and raw radius>0. No clamping.',
            'computation': {'dtype': 'float64', 'block_size': BLOCK, 'cpu_threads': 2,
                            'quantile_scope': 'all valid points; exact linear interpolation',
                            'Q_eigensolver': 'torch.linalg.eigvalsh, default lower triangle; no positive clamping'},
            'thresholds': {'extent': extent, 'percent_dense': percent_dense, 'clone_split_radius': tau,
                           'oversize_radius': prune_tau, 'native_small_log_threshold_python': math.log(tau),
                           'native_small_log_threshold_float32': float(torch.tensor(math.log(tau), dtype=torch.float32)),
                           'native_oversize_log_threshold_python': math.log(prune_tau),
                           'native_oversize_log_threshold_float32': float(torch.tensor(math.log(prune_tau), dtype=torch.float32))},
            'statistics': {name: quantiles(value[valid], np) for name, value in arrays.items()},
            'classification': classification, 'density': density_result,
            'oversize_scope': 'Pre-intervention saved parents; not post-split actual pruning decisions.'}


def synthetic_check(out):
    torch, np = cpu_libraries()
    start = bindings([SELF, READER, PROTOCOL, UTILS])
    checks = {}
    n = 6
    p = {key: torch.zeros((n, dim), dtype=torch.float32) for key, dim in GEOMETRY_SHAPES.items()}
    p['_left_isoclinic_rotations'][:, 0] = 1
    p['_right_isoclinic_rotations'][:, 0] = 1
    p['_spatial_scales'][:] = math.log(.5)
    p['_temporal_scales'][:] = math.log(2.)
    # Same Sigma with a different latent-axis ordering, with native threshold 1.
    p['_spatial_scales'][1] = torch.tensor([math.log(2.), math.log(.5), math.log(.5)])
    p['_temporal_scales'][1] = math.log(.5)
    p['_left_isoclinic_rotations'][1] = torch.tensor([0., 1., 0., 0.])
    p['_right_isoclinic_rotations'][1] = torch.tensor([0., 0., 1., 0.])
    p['_spatial_scales'][2] = math.log(2.)
    p['_left_isoclinic_rotations'][4] = 0
    p['_spatial_scales'][5, 0] = float('nan')
    p = {key: torch.nn.Parameter(value) for key, value in p.items()}
    den = torch.tensor([[1., 1., 0., 1., 1., 0.], [4., 3., 2., 1., 0., 0.]], dtype=torch.float32)
    a = analyze_arrays(p, den, 100., .01, 2., 8, torch, np)
    assert a['N'] == 6 and a['valid_points'] == 4
    assert [v['clone_split_exp64']['denominator'] for v in a['classification'].values()] == [4, 3, 3]
    assert a['classification']['all_valid_points']['clone_split_exp64']['raw_false_Q_true'] == 1
    checks['algebra_invalid_points_and_three_denominators'] = True
    R = rotation_function(torch)(torch.tensor([[1., 2., 3., 4.]], dtype=torch.float64),
                                torch.tensor([[4., -1., 2., -3.]], dtype=torch.float64))
    assert torch.max(torch.abs(R @ R.transpose(1, 2) - torch.eye(4))).item() < 1e-12
    checks['float64_source_rotation_orthogonality'] = True
    strict = np.array([True, False, False, False, False])
    tied = np.array([False, True, True, True, False])
    cats = {'first': np.array([True, True, False, False, False]), 'second': np.array([False, False, True, True, True])}
    bound = tie_bounds(strict, tied, 2, cats)
    all_counts = {name: [] for name in cats}
    for choice in itertools.combinations(np.where(tied)[0], 2):
        selected = strict.copy(); selected[list(choice)] = True
        for name, cat in cats.items(): all_counts[name].append(int((selected & cat).sum()))
    for name, values in all_counts.items():
        assert bound[name]['lower'] == min(values) and bound[name]['upper'] == max(values)
    checks['cap_tie_bounds_match_exhaustive_small_fixture'] = True
    d = torch.tensor([[1.]*5, [4., 3., 3., 3., 0.]], dtype=torch.float32)
    replay, _, _ = density_replay(d, 2., 8, cats, torch, np)
    assert replay['cutoff'] == 3. and replay['slots_at_cutoff'] == 2 and replay['cap_limited']
    full, _, _ = density_replay(d, 2., 5, cats, torch, np)
    assert full['selected_parent_bounds']['all_model_qualified_parents']['upper'] == 0
    checks['truncated_and_full_cap_paths'] = True
    # Classification uses exact float32 scalar casting, not a tolerance band.
    log_tau = torch.tensor(math.log(2.), dtype=torch.float32)
    logs = torch.stack((torch.nextafter(log_tau, torch.tensor(-math.inf)), log_tau,
                        torch.nextafter(log_tau, torch.tensor(math.inf))))
    native = logs <= math.log(2.)
    analytical = logs.double().exp() <= 2.
    assert native.tolist() == [True, True, False]
    assert int((native != analytical).sum()) == 1
    checks['float32_log_float64_exp_boundary_retained'] = True
    assert_cpu(torch)
    changed = differences(start)
    assert not changed
    report = {'schema': 'conditional_shape.synthetic.v1', 'all_passed': all(checks.values()),
              'checks': checks, 'bindings': start, 'original_bound_files_unchanged': True,
              'real_checkpoint_loaded': False, 'image_files_opened': False, 'image_pixel_values_accessed_or_decoded': False,
              'quality_files_read': False, 'cuda_initialized': False,
              'torch_version': str(torch.__version__), 'numpy_version': str(np.__version__),
              'small_fixture_result': a, 'tie_bounds': bound,
              'log_exp_boundary': {'logs_float32': logs.tolist(), 'native_log32': native.tolist(),
                                   'exp64': analytical.tolist()}, 'created_utc': now()}
    write_json(out, report)
    return {'all_passed': True, 'checks': len(checks), 'out': str(out), 'sha256': sha256(out)}


def source_paths():
    raw = subprocess.check_output(['git', 'ls-files', '-z', '--', 'src'], cwd=ROOT)
    paths = [ROOT / name for name in raw.decode('utf-8').split('\0') if name]
    assert paths and all(p.is_file() for p in paths)
    return paths


def prepare(out, reader_check, synthetic_receipt):
    assert 'torch' not in sys.modules
    import yaml
    assert reader_check and synthetic_receipt
    receipts = [Path(reader_check).resolve(), Path(synthetic_receipt).resolve()]
    reader_receipt, our_receipt = [json.loads(path.read_text(encoding='utf-8')) for path in receipts]
    assert reader_receipt['all_passed'] and reader_receipt['synthetic_only']
    assert reader_receipt['real_snapshot_tensors_loaded'] is False
    assert reader_receipt['reader_sha256'] == sha256(READER), 'Stale reader synthetic receipt'
    assert our_receipt['all_passed'] and our_receipt['real_checkpoint_loaded'] is False
    assert our_receipt['original_bound_files_unchanged'] and not differences(our_receipt['bindings'])
    assert our_receipt['bindings'][str(SELF)] == sha256(SELF), 'Stale statistics synthetic receipt'
    assert reader_receipt['cuda_initialized'] is False and our_receipt['cuda_initialized'] is False
    paths = source_paths() + [SELF, READER, PROTOCOL, ROOT / 'deployment/run.py'] + receipts
    snapshots, runs = [], {}
    for name in RUNS:
        run_path = ROOT / 'reports' / name / 'run.json'
        cfg_path = ROOT / 'configs' / (name + '.yaml')
        run = json.loads(run_path.read_text(encoding='utf-8'))
        cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
        assert run['name'] == name and run['seed'] == 1 and run['iterations'] == 30000
        assert run['config_sha256'] == sha256(cfg_path) and run['config_unchanged']
        assert cfg['TRAINING']['MODEL_NAME'] == name and cfg['GLOBAL']['RANDOM_SEED'] == 1
        assert cfg['TRAINING']['DENSIFICATION_PERCENT_DENSE'] == .01
        assert cfg['TRAINING']['DENSIFICATION_GRAD_THRESHOLD'] == .0002
        assert cfg['TRAINING']['MAX_GAUSSIANS'] == 1500000
        manifest_path = Path(cfg['DATASET']['PATH']) / 'alignment.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        assert len(manifest['train']) == 644 and len(manifest['test']) == 92
        assert manifest['width'] == 320 and manifest['height'] == 240
        paths += [run_path, cfg_path, manifest_path]
        for step in STEPS:
            cp = Path(run['model_path']) / 'checkpoints' / f'recovery_{step:08d}.resume'
            assert cp.is_file(), str(cp)
            paths.append(cp)
            snapshots.append({'run': name, 'completed': step, 'path': str(cp.resolve())})
        historic = run['source_hashes_at_launch']
        for rel in ('src/Methods/FasterGS4D/utils.py', 'src/Methods/FasterGS4D/Model.py'):
            assert historic[rel] == sha256(ROOT / rel), f'Unreviewed core shape source drift: {rel}'
        runs[name] = {'run_path': str(run_path), 'config_path': str(cfg_path), 'manifest_path': str(manifest_path),
                      'training_config': cfg['TRAINING'], 'dataset_config': cfg['DATASET'],
                      'launch_source_differences_from_current': {rel: {'at_launch': digest, 'current': sha256(ROOT/rel) if (ROOT/rel).is_file() else None}
                          for rel, digest in historic.items() if not (ROOT/rel).is_file() or sha256(ROOT/rel) != digest}}
    before = bindings(paths)
    changed = differences(before)
    assert not changed, changed
    metadata = {'schema': 'conditional_shape.metadata.v1', 'created_utc': now(),
        'snapshots': snapshots, 'runs': runs, 'bindings': before, 'reader_check': str(receipts[0]),
        'synthetic_check': str(receipts[1]), 'prepare_deserialized_checkpoint': False,
        'torch_imported': 'torch' in sys.modules, 'original_bound_files_unchanged': True,
        'block_size': BLOCK, 'cpu_threads': 2, 'quantile_percentiles': list(PERCENTILES),
        'interpretation': 'Fixed four states, no quality gate, no training qualification, no cross-run primitive correspondence.'}
    assert not metadata['torch_imported']
    write_json(out, metadata)
    return {'prepared': True, 'snapshots': 4, 'bound_files': len(before), 'out': str(out), 'sha256': sha256(out)}


def run_audit(metadata_path, out):
    torch, np = cpu_libraries()
    metadata_path = metadata_path.resolve()
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    assert metadata['schema'] == 'conditional_shape.metadata.v1'
    expected = dict(metadata['bindings']); expected[str(metadata_path)] = sha256(metadata_path)
    assert expected[str(SELF)] == sha256(SELF) and expected[str(READER)] == sha256(READER)
    assert not differences(expected), 'Frozen input differs before run'
    assert [(s['run'], s['completed']) for s in metadata['snapshots']] == list(itertools.product(RUNS, STEPS))
    out.mkdir(parents=True, exist_ok=False)
    artifacts = ROOT / 'artifacts/conditional_shape_audit' / out.name
    artifacts.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location('phase09_passive_reader', READER)
    reader = importlib.util.module_from_spec(spec); sys.modules[spec.name] = reader; spec.loader.exec_module(reader)
    results, failures, run_failed = [], [], False
    write_json(out/'started.json', {'started_utc': now(), 'metadata': str(metadata_path), 'bindings': expected})
    try:
        for item in metadata['snapshots']:
            tag = f"{item['run']}_{item['completed']:08d}"
            try:
                bundle, read_info = reader.load_passive(Path(item['path']))
                s = reader.extract_structure(bundle)
                run_info = metadata['runs'][item['run']]
                assert s['next_iteration'] == item['completed']
                assert s['config_sha256'] == expected[run_info['config_path']]
                assert s['manifest_sha256'] == expected[run_info['manifest_path']]
                assert s['model_state']['num_iterations_trained'] == item['completed']
                assert s['model_state']['model_name'] == item['run']
                thresholds = s['thresholds']
                for name in ('DENSIFICATION_GRAD_THRESHOLD', 'MAX_GAUSSIANS', 'DENSIFICATION_PERCENT_DENSE',
                             'DENSIFICATION_START_ITERATION', 'DENSIFICATION_END_ITERATION', 'DENSIFICATION_INTERVAL', 'OPACITY_RESET_INTERVAL'):
                    assert thresholds[name] == run_info['training_config'][name], name
                parameters, density = s['parameters'], s['densification_info']
                array_path = artifacts/item['run']/f"recovery_{item['completed']:08d}_density.npy"
                array_path.parent.mkdir(parents=True, exist_ok=True)
                assert density.device.type == 'cpu' and density.dtype == torch.float32
                with array_path.open('xb') as f:
                    np.save(f, density.detach().numpy(), allow_pickle=False)
                result = analyze_arrays(parameters, density, float(s['training_cameras_extent']),
                    float(s['percent_dense']), float(thresholds['DENSIFICATION_GRAD_THRESHOLD']),
                    int(thresholds['MAX_GAUSSIANS']), torch, np)
                result.update(snapshot=item, next_iteration=s['next_iteration'], stored_thresholds=thresholds,
                    config_sha256=s['config_sha256'], manifest_sha256=s['manifest_sha256'],
                    data_identity=run_info['dataset_config'], reader_info=read_info,
                    raw_tensor_shapes_dtypes={key: {'shape': list(v.shape), 'dtype': str(v.dtype), 'device': str(v.device)}
                                              if isinstance(v, torch.Tensor) else {'value': None} for key,v in parameters.items()},
                    density_artifact={'path': str(array_path), 'sha256': sha256(array_path), 'shape': list(density.shape), 'dtype': str(density.dtype)},
                    research_launch=s['research_launch'], cuda_initialized=False,
                    source_identity_note='Current sources bound; launch differences explicitly retained in metadata. No current Trainer methods executed.')
                assert_cpu(torch)
                changed = differences(expected)
                result['original_bound_files_unchanged'] = not changed
                result['changed_bound_files'] = changed
                if changed: raise RuntimeError('Inputs changed during snapshot audit: '+str(changed))
                write_json(out/(tag+'.json'), result)
                results.append({'run': item['run'], 'completed': item['completed'], 'result': str(out/(tag+'.json')),
                                'sha256': sha256(out/(tag+'.json')), 'N': result['N'], 'valid_points': result['valid_points'],
                                'classification': result['classification'], 'density_budget': result['density']})
                print(json.dumps({'snapshot_complete': tag, 'N': result['N'], 'valid_points': result['valid_points']}), flush=True)
                del bundle, s, parameters, density, result
                gc.collect()
            except BaseException as error:
                run_failed = True
                failure = {'snapshot': item, 'error_type': type(error).__name__, 'error': str(error),
                           'traceback': traceback.format_exc(), 'created_utc': now()}
                failures.append(failure); write_json(out/(tag+'_failure.json'), failure)
                raise
    except BaseException:
        run_failed = True
        raise
    finally:
        changed = differences(expected)
        assert_cpu(torch)
        summary = {'schema': 'conditional_shape.audit.v1', 'complete': len(results)==4 and not run_failed and not failures and not changed,
            'created_utc': now(), 'metadata_path': str(metadata_path), 'bindings': expected,
            'original_bound_files_unchanged': not changed, 'changed_bound_files': changed,
            'snapshots': results, 'failures': failures, 'cuda_initialized': False,
            'image_files_opened': False, 'image_pixel_values_accessed_or_decoded': False, 'quality_files_read': False,
            'mmap_note': 'Recovery may contain training-image tensors; their metadata/storage is mapped passively but pixel values are not accessed. Full-file SHA reads uninterpreted bytes.',
            'cpu_threads': torch.get_num_threads(),
            'torch_version': str(torch.__version__), 'numpy_version': str(np.__version__),
            'interpretation': ['Independent snapshot readouts; RGB/IR have different primitive identities and histories.',
                'No ROI geometry evidence, no IR causal attribution, no quality gate, no automatic next experiment.',
                'Same-state cap eligibility does not determine actual future GPU topk tied identities or post-prune count.']}
        write_json(out/'summary.json', summary)
    assert summary['complete']
    return {'complete': True, 'out': str(out), 'summary_sha256': sha256(out/'summary.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--synthetic', action='store_true')
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--reader-check', type=Path)
    parser.add_argument('--synthetic-check', type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.out.exists(): raise FileExistsError('Refusing to overwrite '+str(args.out))
    try:
        if args.prepare: result = prepare(args.out, args.reader_check, args.synthetic_check)
        elif args.run:
            assert args.metadata, '--metadata required'
            result = run_audit(args.metadata, args.out)
        else: result = synthetic_check(args.out)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException as error:
        failure_path = args.out.with_name(args.out.name+'.failure.json')
        if not failure_path.exists():
            write_json(failure_path, {'failed_utc': now(), 'error_type': type(error).__name__, 'error': str(error),
                'traceback': traceback.format_exc(), 'argv': sys.argv, 'helper_sha256': sha256(SELF)})
        raise


if __name__ == '__main__':
    main()
