"""Controlled saved-state moment-coupling diagnostic, never training a model.

Metadata/CPU actions use only the standard library. GPU action is explicit and
requires the frozen protocol, metadata and successful numerical gate bindings.
Old 04B/C inputs remain immutable; new observers receive their own calibration.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'reports/PROTOCOL_07_MOMENT_COUPLING_DIAGNOSTIC.md'
METADATA = ROOT / 'reports/moment_coupling_metadata.json'
GATE = ROOT / 'reports/moment_coupling_numerical_checks.json'
NUMERICAL_CHECKER = ROOT / 'deployment/check_moment_coupling.py'
CONFIG = ROOT / 'configs/val_ir_s1.yaml'
MANIFEST = ROOT / 'data/validation/alignment.json'
MODULE = ROOT / 'src/Methods/FasterGS4D/MomentCoupling.py'
MODULE_SOURCES = (MODULE, MODULE.with_name('MomentCouplingCuda') / 'bindings.cpp',
                  MODULE.with_name('MomentCouplingCuda') / 'moment.cu')
ITERATIONS = (15000, 30000)
TARGET_TIMES = (.125, .375, .625, .875)
SHARED = ('spatial_means', 'temporal_means', 'spatial_scales', 'temporal_scales',
          'left_isoclinic_rotations', 'right_isoclinic_rotations', 'opacities')
PRIVATE = ('sh_coefficients_0', 'sh_coefficients_rest', 'thermal_dc')
METRICS = ('native_rgb_loss_mean', 'roi_gradient_MAE_pooled')
REFERENCE_LABELS = ('joint_pre', 'joint_mid', 'joint_post')
STATE_ORDER = ('joint_pre', 'joint_control', 'rgb_only', 'sumsq', 'dose_sumsq', 'joint_mid',
               'noncancel', 'dose_noncancel', 'joint_post')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def tracked_sources():
    names = git('ls-files', 'src').decode().splitlines()
    require(names, 'No tracked training sources')
    return {name: sha(ROOT / name) for name in names}


def choose_observers(train, batches, old_observers):
    require(len(train) == 644 and len(batches) == 8 and all(len(batch) == 4 for batch in batches),
            'Expected fixed644 train and 8x4 gradient views')
    excluded = {index for batch in batches for index in batch} | set(old_observers)
    require(len(excluded) == 40, 'Original gradient/observer sets must have40 distinct rows')
    selected, details = [], []
    for camera in ('left', 'right'):
        eligible = [index for index, frame in enumerate(train)
                    if index not in excluded and f'_{camera}_rgb_' in Path(frame['rgb']).name]
        require(len(eligible) >= 4, 'Too few eligible camera rows')
        for target in TARGET_TIMES:
            index = min((i for i in eligible if i not in selected),
                        key=lambda i: (abs(train[i]['timestamp'] - target), i))
            selected.append(index)
            details.append({'train_index': index, 'camera': camera, 'target_timestamp': target,
                            'actual_timestamp': train[index]['timestamp'],
                            'absolute_timestamp_distance': abs(train[index]['timestamp'] - target),
                            'rgb': train[index]['rgb'], 'thermal': train[index]['thermal']})
    require(len(set(selected)) == 8 and not set(selected) & excluded, 'Observer selection overlaps/exhausts')
    return selected, details


def historical_source_audit(old_protocol, current, phase05_sources):
    """Accept exact files, verified EOL-only changes and the reviewed phase05 add-on."""
    old = old_protocol['source_sha256']
    admitted_phase05 = {'src/Methods/FasterGS4D/Trainer.py', 'src/Methods/FasterGS4D/ThermalBatch.py'}
    moment_names = {path.relative_to(ROOT).as_posix() for path in MODULE_SOURCES}
    changes, rejected = [], []
    for name in sorted(set(old) | set(current)):
        if old.get(name) == current.get(name):
            continue
        record = {'path': name, 'historical_sha256': old.get(name), 'current_sha256': current.get(name)}
        if name in admitted_phase05 and current.get(name) == phase05_sources.get(name):
            record['classification'] = 'reviewed_phase05_first_mode_compatibility'
        elif name in moment_names and name not in old:
            record['classification'] = 'new_isolated_moment_module'
        elif name in old and name in current:
            try:
                blob = git('show', f'{old_protocol["git_commit"]}:{name}')
            except subprocess.CalledProcessError:
                blob = b''
            normalized = blob.replace(b'\r\n', b'\n')
            old_forms = (blob, normalized, normalized.replace(b'\n', b'\r\n'))
            matches = any(hashlib.sha256(value).hexdigest() == old[name] for value in old_forms)
            if blob and matches and (ROOT / name).read_bytes().replace(b'\r\n', b'\n') == normalized:
                record.update(classification='historical_git_blob_verified_EOL_only',
                              historical_git_blob_sha256=hashlib.sha256(blob).hexdigest())
            else:
                record['classification'] = 'unreviewed_change'
                rejected.append(name)
        else:
            record['classification'] = 'unreviewed_addition_or_removal'
            rejected.append(name)
        changes.append(record)
    require(not rejected, f'Unreviewed historical source changes; root must review: {rejected}')
    return {'historical_git_commit': old_protocol['git_commit'], 'changes': changes,
            'current_source_is_not_claimed_identical_to_historical_source': True,
            'training_iteration_not_called': True}


def prepare_metadata(out):
    require(out.resolve() == METADATA.resolve() and not out.exists(), 'Metadata path must be new canonical file')
    require(PROTOCOL.is_file(), 'Formal protocol is required before metadata preparation')
    git('ls-files', '--error-unmatch', PROTOCOL.relative_to(ROOT).as_posix())
    require(subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', PROTOCOL.relative_to(ROOT).as_posix()],
                           cwd=ROOT).returncode == 0, 'Formal protocol must already be committed unchanged')
    numerical_gate, numerical_bindings = read_numerical_gate(GATE)
    files = [PROTOCOL, CONFIG, MANIFEST, GATE, Path(__file__), ROOT / 'deployment/probe_optimizer_response.py',
             ROOT / 'deployment/probe_render_repeatability.py', ROOT / 'deployment/evaluate.py', *MODULE_SOURCES]
    files.extend(Path(path) for path in numerical_bindings)
    phase05_path = ROOT / 'reports/val_irbatch_s1/launch.json'
    phase05_sources = read_json(phase05_path)['source_hashes']
    files.append(phase05_path)
    source_hashes = tracked_sources()
    require(all(path.relative_to(ROOT).as_posix() in source_hashes for path in MODULE_SOURCES),
            'Commit new moment source files before metadata preparation')
    manifest = read_json(MANIFEST)
    require((manifest['width'], manifest['height']) == (320, 240), 'Changed resolution')
    snapshots, protocols, audits = {}, {}, {}
    for iteration in ITERATIONS:
        cdir = ROOT / 'reports' / f'optimizer_response_repeated_s1_{iteration}'
        bdir = ROOT / 'reports' / f'render_repeatability_s1_{iteration}'
        cp, cr = read_json(cdir / 'protocol.json'), read_json(cdir / 'result.json')
        bp, br = read_json(bdir / 'protocol.json'), read_json(bdir / 'result.json')
        files.extend([cdir / 'protocol.json', cdir / 'result.json', bdir / 'protocol.json', bdir / 'result.json'])
        require(cp['name'] == bp['name'] == 'val_ir_s1' and cr['complete'] is True and br['complete'] is True,
                'Historical diagnostic identity/integrity incomplete')
        require(cp['input_sha256']['config'] == sha(CONFIG) and cp['input_sha256']['manifest'] == sha(MANIFEST),
                'Historical config/manifest identity changed')
        require(cp['input_sha256']['snapshot'] == bp['input_sha256']['snapshot'], 'Snapshot bindings disagree')
        require(cp['observer_indices'] == bp['observer_indices'], 'Historical observers differ')
        require(cr['frozen_parameter_optimizer_sha256'] == br['parameter_optimizer_sha256_before'] ==
                br['parameter_optimizer_sha256_after'], 'Historical state fingerprints differ')
        require(cr['frozen_rng_sha256'] == br['rng_sha256_before'], 'Historical RNG fingerprints differ')
        snapshots[str(iteration)] = {'path': bp['snapshot'], 'sha256': cp['input_sha256']['snapshot'],
                                    'parameter_optimizer_sha256': cr['frozen_parameter_optimizer_sha256'],
                                    'rng_sha256': cr['frozen_rng_sha256'],
                                    'native_binary_sha256': cr['native_binary_sha256'],
                                    'historical_protocol_path': str((cdir / 'protocol.json').resolve())}
        protocols[iteration] = cp
        audits[str(iteration)] = historical_source_audit(cp, source_hashes, phase05_sources)
    first, second = protocols[15000], protocols[30000]
    require(first['rgb_batches'] == second['rgb_batches'] and first['observer_indices'] == second['observer_indices'],
            'Historical frame selection differs between snapshots')
    observers, selection = choose_observers(manifest['train'], first['rgb_batches'], first['observer_indices'])
    hashes = {str(path.resolve()): sha(path) for path in files}
    result = {'schema': 'moment_coupling.metadata.v1', 'status': 'prepared_not_activated',
              'git_commit': git('rev-parse', 'HEAD').decode().strip(),
              'model_name': 'val_ir_s1', 'train_views': 644, 'resolution': [320, 240],
              'rgb_batches': first['rgb_batches'], 'old_observer_indices_excluded': first['observer_indices'],
              'observer_indices': observers, 'observer_selection': selection,
              'selection_rule': 'camera left/right x targets .125/.375/.625/.875, nearest timestamp, tie smallest train index; exclude old32+8',
              'selected_training_metadata': {str(index): manifest['train'][index]
                    for index in [i for batch in first['rgb_batches'] for i in batch] + observers},
              'snapshots': snapshots, 'source_sha256': source_hashes, 'historical_source_audit': audits,
              'input_sha256': hashes, 'images_read': False, 'snapshots_deserialized': False,
              'numerical_gate_sha256': sha(GATE), 'numerical_gate_bindings': numerical_bindings,
              'gpu_used': False, 'torch_imported': 'torch' in sys.modules,
              'new_observer_calibration_required': True, 'state_order': list(STATE_ORDER),
              'gradient_generations_per_batch': 2, 'joint_reference_repeats': 12, 'candidate_repeats': 4,
              'theta0_calibration_repeats': 16, 'training_authorized': False}
    require(all(sha(path) == digest for path, digest in hashes.items()), 'Metadata input changed during preparation')
    require(not result['torch_imported'], 'Metadata preparation imported Torch')
    result['inputs_unchanged_after_preparation'] = True
    write_new(out, result)
    return {'status': result['status'], 'observer_indices': observers, 'out': str(out), 'sha256': sha(out)}


def read_numerical_gate(gate_path):
    gate = read_json(gate_path)
    require(gate['all_passed'] is True and gate['joint_control_native_bitwise'] is True
            and gate['native_bitwise_joint_control'] is True, 'Native numerical gate did not pass')
    require(gate['gpu_requested'] is True and gate['cuda_initialized'] is True
            and gate['original_bound_files_unchanged'] is True, 'Expected an actual unchanged-input GPU numerical gate')
    bindings = gate['bindings']
    require(type(bindings) is dict and bindings, 'Missing numerical-gate file bindings')
    bindings = {str(Path(path).resolve()): digest for path, digest in bindings.items()}
    required = {str(path.resolve()) for path in (*MODULE_SOURCES, NUMERICAL_CHECKER)}
    require(required.issubset(bindings), 'Gate omits a required current moment source binding')
    require(sum(Path(path).suffix.lower() in ('.pyd', '.so') for path in bindings) >= 2,
            'Gate must bind both native and independent compiled kernels')
    for path, digest in bindings.items():
        require(sha(path) == digest, f'Numerical gate file changed: {path}')
    return gate, bindings


def validate_runtime_binding(metadata_path, gate_path):
    metadata = read_json(metadata_path)
    gate, bindings = read_numerical_gate(gate_path)
    require(metadata['schema'] == 'moment_coupling.metadata.v1' and metadata['inputs_unchanged_after_preparation'] is True,
            'Invalid metadata binding')
    require(metadata['numerical_gate_sha256'] == sha(gate_path) and metadata['numerical_gate_bindings'] == bindings,
            'Numerical gate changed after metadata freeze')
    hashes = dict(metadata['input_sha256'])
    for path, digest in bindings.items():
        require(sha(path) == digest, f'Numerical gate file changed: {path}')
        if path in hashes:
            require(hashes[path] == digest, f'Metadata/gate binding disagreement: {path}')
        hashes[path] = digest
    hashes[str(metadata_path.resolve())] = sha(metadata_path)
    hashes[str(gate_path.resolve())] = sha(gate_path)
    require(all(sha(path) == digest for path, digest in hashes.items()), 'A frozen runtime input changed')
    require(tracked_sources() == metadata['source_sha256'], 'Current src differs from metadata preparation')
    committed = [metadata_path, gate_path, PROTOCOL, Path(__file__), NUMERICAL_CHECKER, *MODULE_SOURCES]
    names = [path.resolve().relative_to(ROOT).as_posix() for path in committed]
    git('ls-files', '--error-unmatch', *names)
    require(subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *names], cwd=ROOT).returncode == 0,
            'Commit numerical gate, metadata and final diagnostic code before real snapshot intervention')
    return metadata, gate, hashes


def scalar_stats(values):
    require(bool(values) and all(math.isfinite(value) for value in values), 'Invalid scalar observations')
    return {'count': len(values), 'mean': math.fsum(values) / len(values),
            'min': min(values), 'max': max(values), 'range': max(values) - min(values)}


def dose_ratio(native_norm, target_norm):
    require(all(math.isfinite(value) and value >= 0 for value in (native_norm, target_norm)), 'Invalid dose norm')
    require(native_norm > 0 or target_norm == 0, 'Unconstructible dose: native norm0 but candidate norm>0')
    return target_norm / native_norm if native_norm else 1.0


def compare_states(candidate, reference_blocks, calibration, observers, dose=None):
    def series(state, metric, observer):
        return [row['aggregate'][metric] if observer is None else row['frames'][str(observer)][
                'native_rgb_loss' if metric == METRICS[0] else 'gradient_MAE'] for row in state['records']]
    result = {'aggregate': {}, 'per_observer': {}}
    for observer in (None, *observers):
        destination = result['aggregate'] if observer is None else result['per_observer'].setdefault(str(observer), {})
        for metric in METRICS:
            blocks = [series(block, metric, observer) for block in reference_blocks]
            reference = scalar_stats([value for block in blocks for value in block])
            current = scalar_stats(series(candidate, metric, observer))
            components = {'theta0_16_range': scalar_stats(series(calibration, metric, observer))['range'],
                          'joint_reference_12_range': reference['range'], 'candidate_4_range': current['range'],
                          'joint_reference_block_mean_range': scalar_stats([scalar_stats(b)['mean'] for b in blocks])['range']}
            target = reference
            if dose is not None:
                target = scalar_stats(series(dose, metric, observer))
                components['dose_4_range'] = target['range']
            e = max(components.values())
            delta = current['mean'] - target['mean']
            observed_range = [current['min'] - target['max'], current['max'] - target['min']]
            separated = observed_range[0] > 0 or observed_range[1] < 0
            resolved = separated and abs(delta) > 10 * e
            destination[metric] = {'candidate_4': current, 'reference_12': reference,
                                   'comparison_target': target, 'target_kind': 'dose4' if dose is not None else 'joint12',
                                   'signed_mean_difference': delta, 'empirical_noise_components': components,
                                   'empirical_noise_e': e, 'ten_times_e': 10 * e,
                                   'observed_difference_range': observed_range,
                                   'difference_range_excludes_zero': separated, 'zero_fluctuation_observed': e == 0,
                                   'descriptive_label': ('decrease' if delta < 0 else 'increase') if resolved else 'unresolved',
                                   'is_significance_test': False, 'training_eligibility': False}
    return result


def cpu_check():
    train = [{'rgb': f'Hair_dryer_dark_{"left" if index % 2 == 0 else "right"}_rgb_{index:04d}.png',
              'thermal': f'fake_{index}.png', 'timestamp': index / 644} for index in range(644)]
    batches = [list(range(i, i + 4)) for i in range(0, 32, 4)]
    observers, details = choose_observers(train, batches, list(range(32, 40)))
    require(len(set(observers)) == 8 and Counter(item['camera'] for item in details) == {'left': 4, 'right': 4},
            'Camera-balanced selection failed')
    require(not set(observers) & set(range(40)), 'Excluded rows selected')
    require(observers == choose_observers(train, batches, list(range(32, 40)))[0], 'Selection nondeterministic')
    train[80]['timestamp'], train[82]['timestamp'] = .125 - 1 / 1024, .125 + 1 / 1024
    require(choose_observers(train, batches, list(range(32, 40)))[0][0] == 80, 'Nearest-time tie did not use original index')
    def state(value, count):
        return {'records': [{'aggregate': {metric: value for metric in METRICS},
                             'frames': {'0': {'native_rgb_loss': value, 'gradient_MAE': value}}} for _ in range(count)]}
    baseline, candidate = state(1., 4), state(.5, 4)
    result = compare_states(candidate, [baseline] * 3, state(1., 16), [0])
    require(all(row['descriptive_label'] == 'decrease' for row in result['aggregate'].values()), 'Scalar sign description failed')
    dose = state(.4, 4)
    result = compare_states(candidate, [baseline] * 3, state(1., 16), [0], dose=dose)
    require(all(row['descriptive_label'] == 'increase' and 'dose_4_range' in row['empirical_noise_components']
                for row in result['aggregate'].values()), 'Dose contrast omitted')
    calibration = state(0., 16)
    calibration['records'][-1]['aggregate'] = {metric: .125 for metric in METRICS}
    calibration['records'][-1]['frames']['0'] = {'native_rgb_loss': .125, 'gradient_MAE': .125}
    boundary = compare_states(state(2.75, 4), [state(4., 4)] * 3, calibration, [0])
    require(all(row['descriptive_label'] == 'unresolved' for row in boundary['aggregate'].values()),
            'Exact10e equality must remain unresolved')
    require(dose_ratio(0., 0.) == 1. and dose_ratio(2., 0.) == 0. and dose_ratio(2., 3.) == 1.5,
            'Dose ratio/zero convention differs')
    try:
        dose_ratio(0., 1.)
    except ValueError:
        pass
    else:
        raise AssertionError('Unconstructible dose was substituted')
    require('torch' not in sys.modules, 'CPU interface imported Torch')
    return {'cpu_checks_passed': True, 'synthetic_data_only': True, 'torch_imported': False,
            'gpu_initialized': False, 'real_metadata_read': False, 'native_numerics_tested': False,
            'checks': ['balanced_nearest_time_selection', 'old40_exclusion', 'deterministic_tie_rule',
                       'native_joint_scalar_reference', 'dose_range_and_contrast', 'strict10e_equality_unresolved',
                       'dose_zero_cases_fail_closed'], 'script_sha256': sha(Path(__file__))}


def tensor_stats(tensor, torch):
    if tensor is None:
        return {'unused': True}
    flat = tensor.detach().reshape(-1)
    total = square = 0.0
    minimum, maximum = math.inf, -math.inf
    for start in range(0, flat.numel(), 1048576):
        chunk = flat[start:start + 1048576].double()
        require(bool(torch.isfinite(chunk).all().item()), 'Nonfinite diagnostic tensor')
        total += chunk.sum().item()
        square += (chunk * chunk).sum().item()
        minimum, maximum = min(minimum, chunk.min().item()), max(maximum, chunk.max().item())
    return {'unused': False, 'count': flat.numel(), 'sum_float64': total, 'l2_norm_float64': math.sqrt(square),
            'mean': total / flat.numel() if flat.numel() else None,
            'min': minimum if flat.numel() else None, 'max': maximum if flat.numel() else None}


def displacement_stats(positions, frozen, base):
    result = {}
    for name in frozen.names:
        delta = positions[name].double() - frozen.saved[name]['parameter'].double()
        result[name] = tensor_stats(delta, base.torch)
    return result


def q_statistics(bundle, base):
    torch = base.torch
    result = {}
    for name, cached in bundle.items():
        require(cached.total is not None, f'Missing native total gradient: {name}')
        arrays = {key: getattr(cached, key).detach().reshape(-1) if getattr(cached, key) is not None else None
                  for key in ('rgb', 'ir', 'total')}
        sums = dict.fromkeys(('joint', 'sumsq', 'noncancel', 'cross_rgb_ir'), 0.0)
        negative, addition_difference_square, addition_difference_max = 0, 0.0, 0.0
        count = arrays['total'].numel()
        for start in range(0, count, 1048576):
            total = arrays['total'][start:start + 1048576].double()
            rgb = arrays['rgb'][start:start + 1048576].double() if arrays['rgb'] is not None else torch.zeros_like(total)
            ir = arrays['ir'][start:start + 1048576].double() if arrays['ir'] is not None else torch.zeros_like(total)
            joint, separate = total.square(), rgb.square() + ir.square()
            sums['joint'] += joint.sum().item()
            sums['sumsq'] += separate.sum().item()
            sums['noncancel'] += torch.maximum(joint, separate).sum().item()
            product = rgb * ir
            sums['cross_rgb_ir'] += product.sum().item()
            negative += int((product < 0).sum().item())
            difference = total - (rgb + ir)
            addition_difference_square += difference.square().sum().item()
            addition_difference_max = max(addition_difference_max, difference.abs().max().item())
        result[name] = {'count': count, 'rgb_hook_calls': cached.rgb_calls, 'ir_hook_calls': cached.ir_calls,
                        'instantaneous_q_float64_recomputation_sums': sums,
                        'q_is_float64_description_not_kernel_bitwise_q': True,
                        'kernel_sumsq_uses_fmaf_rgb_rgb_ir_squared': True,
                        'noncancel_definition': 'max(native_total_squared, task_square_sum)',
                        'negative_rgb_ir_product_count': negative,
                        'native_total_minus_float64_task_sum_l2': math.sqrt(addition_difference_square),
                        'native_total_minus_float64_task_sum_max_abs': addition_difference_max,
                        'native_total_not_replaced_by_task_sum': True}
    return result


def gradient_generation(trainer, views, indices, frozen, saved_rng, moment, base):
    torch = base.torch
    frozen.restore(verify=True)
    base.put_rng(saved_rng)
    frozen.optimizer.zero_grad(set_to_none=True)
    private_calls = {name: {'rgb': 0, 'ir': 0} for name in PRIVATE}
    phase, handles = [None], []
    before_hooks = {name: len(getattr(parameter, '_backward_hooks', None) or {})
                    for name, parameter in frozen.parameters.items()}
    losses = []
    try:
        for name in PRIVATE:
            def hook(gradient, name=name):
                require(phase[0] in ('rgb', 'ir'), 'Private backward outside a known phase')
                require((name == 'thermal_dc') == (phase[0] == 'ir'), f'Unexpected private cross-task dependency: {name}')
                private_calls[name][phase[0]] += 1
                return None
            handles.append(frozen.parameters[name].register_hook(hook))
        with moment.TaskGradientCache(frozen.optimizer) as capture:
            for slot, index in enumerate(indices):
                view = views[index]
                prediction, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color)
                loss = base.native_loss(prediction, view.rgb) / 4
                require(bool(torch.isfinite(prediction).all().item()) and math.isfinite(loss.detach().item()),
                        'Nonfinite RGB gradient-generation image/loss')
                losses.append({'phase': 'rgb', 'slot': slot, 'index': index, 'weighted_loss': loss.detach().item()})
                phase[0] = 'rgb'
                with capture.phase('rgb'):
                    loss.backward()
                phase[0] = None
                if slot == 0:
                    thermal, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color, thermal=True)
                    loss_ir = .1 * (thermal - trainer.thermal_targets[index].to(thermal).div(255.)).abs().mean()
                    require(bool(torch.isfinite(thermal).all().item()) and math.isfinite(loss_ir.detach().item()),
                            'Nonfinite IR gradient-generation image/loss')
                    losses.append({'phase': 'ir', 'slot': 0, 'index': index, 'weighted_loss': loss_ir.detach().item()})
                    phase[0] = 'ir'
                    with capture.phase('ir'):
                        loss_ir.backward()
                    phase[0] = None
            require(capture.phase_calls == {'rgb': 4, 'ir': 1}, 'Wrong backward schedule')
            bundle = capture.snapshot()
        del capture  # Drop the original hook cache before storing diagnostic states.
        totals = {name: None if parameter.grad is None else parameter.grad.detach().clone()
                  for name, parameter in frozen.parameters.items()}
    finally:
        for handle in handles:
            handle.remove()
    require(before_hooks == {name: len(getattr(parameter, '_backward_hooks', None) or {})
                             for name, parameter in frozen.parameters.items()}, 'Gradient hooks leaked')
    require(private_calls == {'sh_coefficients_0': {'rgb': 4, 'ir': 0},
                              'sh_coefficients_rest': {'rgb': 4, 'ir': 0},
                              'thermal_dc': {'rgb': 0, 'ir': 1}}, 'Private dependency counts differ')
    require(all(bundle[name].parameter is frozen.parameters[name]
                and torch.equal(bundle[name].total.view(torch.int32), totals[name].view(torch.int32))
                for name in SHARED), 'Captured total differs from native accumulated gradient')
    require(all(value is None or bool(torch.isfinite(value).all().item()) for value in totals.values()),
            'Nonfinite native total gradient')
    require(all(value is None or bool(torch.isfinite(value).all().item()) for entry in bundle.values()
                for value in (entry.rgb, entry.ir)), 'Nonfinite task gradient cache')
    require(all(bundle[name].rgb_calls == 4 and bundle[name].ir_calls == 1 for name in SHARED), 'Shared dependency counts differ')
    rgb = {name: bundle[name].rgb if name in SHARED else totals[name] if name.startswith('sh_coefficients_') else None
           for name in frozen.names}
    ir = {name: bundle[name].ir if name in SHARED else totals[name] if name == 'thermal_dc' else None
          for name in frozen.names}
    task_cpu = {name: {task: base.cpu_clone(values[name]) for task, values in
                     (('rgb', rgb), ('ir', ir), ('native_total', totals))} for name in frozen.names}
    return bundle, totals, rgb, task_cpu, {'losses_in_native_order': losses, 'private_hook_calls': private_calls,
                                         'hooks_removed': True, 'shared_q_statistics': q_statistics(bundle, base),
                                         'rng_after_backward_sha256': base.tree_hash(base.get_rng())}


def compare_gradient_generations(first, second, base):
    result = {}
    for name in first:
        result[name] = {}
        for task in ('rgb', 'ir', 'native_total'):
            a, b = first[name][task], second[name][task]
            require((a is None) == (b is None), 'Gradient dependency changes across generation repetitions')
            result[name][task] = {'unused': True} if a is None else {
                **base.vector_stats(a, b), 'difference': tensor_stats(b.double() - a.double(), base.torch),
                'bitwise_equal': base.torch.equal(a.view(base.torch.int32), b.view(base.torch.int32))}
    return {'groups': result, 'same_frozen_state_rng_and_view_order': True,
            'only_two_realizations_not_a_variance_distribution': True}


def take_step(mode, gradients, bundle, frozen, moment, base):
    torch = base.torch
    frozen.restore(verify=True)
    for name, parameter in frozen.parameters.items():
        parameter.grad = None if gradients[name] is None else gradients[name].detach().clone()
    if mode in ('native_joint', 'rgb_only'):
        frozen.optimizer.step()
        backend_record = {'mode': mode, 'backend': 'original native FusedAdam'}
    else:
        backend_record = moment.step(frozen.optimizer, bundle, mode=mode)
    positions, state_fields, signatures = {}, {}, {}
    for group in frozen.groups:
        name, parameter = group['name'], group['params'][0]
        state = frozen.optimizer.state[parameter]
        before = frozen.saved[name]['state']['step']
        require(type(state['step']) is int and state['step'] == before + int(gradients[name] is not None and parameter.numel() > 0),
                f'Unexpected integer step advance: {mode}/{name}')
        require(bool(torch.isfinite(parameter).all().item()), f'Nonfinite {mode} parameter')
        positions[name] = parameter.detach().to('cpu', copy=True)
        state_fields[name] = {'step_before': before, 'step_after': state['step'],
                             'first_moment_after': tensor_stats(state['exp_avg'], torch),
                             'second_moment_after': tensor_stats(state['exp_avg_sq'], torch)}
        signatures[name] = {'parameter': base.tree_hash(positions[name]),
                            'first_moment': base.tree_hash(state['exp_avg']),
                            'second_moment': base.tree_hash(state['exp_avg_sq']), 'step': state['step']}
    return positions, {'backend': backend_record, 'state_fields': state_fields,
                       'state_component_sha256': signatures, 'displacements_from_theta0': displacement_stats(positions, frozen, base)}


def construct_dose(candidate, joint, frozen, base):
    torch = base.torch
    positions, records = dict(joint), {}
    for name in SHARED:
        start = frozen.saved[name]['parameter']
        start64 = start.double()
        dj, dc = joint[name].double() - start64, candidate[name].double() - start64
        native_norm = math.sqrt(base.dot64(dj, dj))
        target_norm = math.sqrt(base.dot64(dc, dc))
        require(native_norm > 0 or target_norm == 0,
                f'Unconstructible dose: native joint norm0 but candidate norm>0 for {name}; no substitute')
        rho = dose_ratio(native_norm, target_norm)
        scaled = dj * rho
        positions[name] = (start64 + scaled).to(dtype=start.dtype)
        require(bool(torch.isfinite(positions[name]).all().item()), f'Nonfinite dose: {name}')
        actual = positions[name].double() - start64
        actual_norm = math.sqrt(base.dot64(actual, actual))
        records[name] = {'native_joint_displacement_norm': native_norm, 'candidate_target_displacement_norm': target_norm,
                         'rho_float64': rho, 'scaled_displacement_norm_before_parameter_addition': math.sqrt(base.dot64(scaled, scaled)),
                         'actual_displacement_norm_after_float32_parameter_addition': actual_norm,
                         'absolute_norm_residual': actual_norm - target_norm,
                         'relative_norm_residual': (actual_norm - target_norm) / target_norm if target_norm else None,
                         'zero_target_and_actual': target_norm == actual_norm == 0,
                         'both_zero_uses_rho1': native_norm == target_norm == 0,
                         'construction': 'cast stored float32 positions to float64 before all subtraction/scaling/addition; cast final position once to float32',
                         'rho_not_tuned_after_quantization': True}
    return positions, {'groups': records, 'private_heads_equal_native_joint': True,
                       'scope': 'forward-only theta0-to-joint displacement control; not a trainable optimizer',
                       'exact_norm_equality_not_claimed': True}


def run_diagnostic(args):
    out = args.out.resolve() if args.out else ROOT / 'reports' / f'moment_coupling_s1_{args.iteration}'
    require(out.is_relative_to(ROOT / 'reports'), 'Output must stay under repository reports')
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), f'Refusing to overwrite existing evidence: {out}')
    result = {'complete': False, 'snapshot_iteration': args.iteration, 'conditions': [],
              'model_saved': False, 'training_performed': False,
              'scope': 'training-only saved-LR conditional response, not continuation or official PNG metrics',
              'raw_metric_domain': 'unclamped native RGB render; no PNG quantization',
              'gradient_order': 'R0,I0,R1,R2,R3; unlike old04C separated task accumulation',
              'gradient_generations_per_batch': 2, 'state_order': list(STATE_ORDER)}
    frozen = saved_rng = other_hash = other_state = base = None
    hashes, image_hashes, native_binaries = {}, {}, {}
    error = None
    started = time.monotonic()
    try:
        metadata, gate, hashes = validate_runtime_binding(args.metadata.resolve(), args.gate.resolve())
        snapshot_binding = metadata['snapshots'][str(args.iteration)]
        snapshot = Path(snapshot_binding['path']).resolve()
        require(snapshot.is_relative_to(ROOT / 'output') and snapshot.suffix == '.resume', 'Only trusted local resume inputs')
        require(sha(snapshot) == snapshot_binding['sha256'], 'Historical snapshot bytes changed')
        hashes[str(snapshot)] = snapshot_binding['sha256']
        write_new(out / 'protocol.json', {'metadata_path': str(args.metadata.resolve()),
                  'metadata_sha256': sha(args.metadata), 'numerical_gate_path': str(args.gate.resolve()),
                  'numerical_gate_sha256': sha(args.gate), 'snapshot': str(snapshot),
                  'input_sha256': hashes, 'source_sha256': metadata['source_sha256'],
                  'git_commit': git('rev-parse', 'HEAD').decode().strip(),
                  'git_dirty': git('status', '--porcelain').decode().splitlines(),
                  'observer_indices': metadata['observer_indices'], 'rgb_batches': metadata['rgb_batches'],
                  'state_order': list(STATE_ORDER), 'gradient_generations_per_batch': 2,
                  'scope': result['scope'], 'raw_metric_domain': result['raw_metric_domain']})
        import probe_optimizer_response as base_module
        base = base_module
        base.runtime()
        torch, np = base.torch, base.np
        import Framework
        from Implementations import Datasets, Methods
        from PIL import Image
        import probe_render_repeatability as repeat
        Framework.setup(config_path=CONFIG, require_custom_config=True)
        cfg = Framework.config
        require(cfg.GLOBAL.RANDOM_SEED == 1 and Path(cfg.DATASET.PATH).resolve() == MANIFEST.parent.resolve(),
                'Wrong configuration seed/data')
        dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
        observers, batches = metadata['observer_indices'], metadata['rgb_batches']
        selected = [index for batch in batches for index in batch] + observers
        all_train_views = dataset.data['train']
        require(len(all_train_views) == 644 and len(set(selected)) == 40, 'Unexpected training selection')
        views = {index: all_train_views[index] for index in selected}
        dataset.data['train'] = [views[index] for index in selected]
        dataset.data['test'], dataset.data['val'] = [], []  # Clear before any image preloading.
        Methods.import_method(cfg.GLOBAL.METHOD_TYPE)
        from Methods.FasterGS4D import MomentCoupling as moment
        require(set(moment.SHARED_GROUPS) == set(SHARED), 'Moment-module group identity differs')
        from Methods.FasterGS4D.Recovery import prepare_restored_trainer, restore_rng
        from Methods.FasterGS4D.FasterGS4DCudaBackend import FusedAdam
        loaded = torch.load(snapshot, weights_only=False)
        require(loaded['version'] == 1 and loaded['next_iteration'] == args.iteration, 'Wrong recovery iteration/version')
        require(loaded['config_sha256'] == sha(CONFIG) and loaded['manifest_sha256'] == sha(MANIFEST), 'Recovery input binding differs')
        trainer = prepare_restored_trainer(loaded)
        require(trainer.model.model_name == 'val_ir_s1' and trainer.model.num_iterations_trained == args.iteration, 'Wrong recovery identity')
        require(trainer.NUM_ITERATIONS == 30000 and trainer.BATCH_SIZE == 4 and trainer.THERMAL_WEIGHT == .1,
                'Unexpected original training budget/weight')
        require(trainer.GUIDANCE_MODE == 'none' and not trainer.THERMAL_PROJECT and not trainer.THERMAL_DYNAMIC,
                'Unsupported historical IR variant')
        require(getattr(trainer, 'THERMAL_BATCH_MODE', 'first') == 'first', 'Expected original first-IR mode')
        require(trainer.LOSS.LAMBDA_L1 == .8 and trainer.LOSS.LAMBDA_DSSIM == .2 and not trainer.RUN_VALIDATION
                and not trainer.USE_RANDOM_BACKGROUND_COLOR and not trainer.DATA.PRECOMPUTE_RAYS
                and trainer.DATA.FIELDS == ['rgb'], 'Training image/loss settings differ')
        old_protocol = read_json(snapshot_binding['historical_protocol_path'])
        launch_sources = trainer.research_launch['source_hashes']
        require(all(old_protocol['source_sha256'].get(name) == digest for name, digest in launch_sources.items()),
                'Snapshot launch source map disagrees with its historical04C protocol')
        result['historical_launch_source_sha256'] = launch_sources
        result['historical_source_audit'] = metadata['historical_source_audit'][str(args.iteration)]
        trainer._prepare_dataset(0, dataset)
        restore_rng(loaded)
        saved_rng = base.cpu_clone(base.get_rng())
        rng_hash = base.tree_hash(saved_rng)
        require(rng_hash == snapshot_binding['rng_sha256'], 'Restored RNG differs from historical snapshot fingerprint')
        frozen = base.FrozenOptimizer(trainer.model.gaussians.optimizer)
        require(isinstance(frozen.optimizer, FusedAdam), 'Expected original native FusedAdam')
        require(set(frozen.names) == set(SHARED + PRIVATE) and set(frozen.parameters.values()) == set(trainer.model.parameters()),
                'Unexpected parameter group/object identity')
        require(not list(trainer.model.named_buffers()), 'Unexpected mutable model buffers')
        require(frozen.signature == snapshot_binding['parameter_optimizer_sha256'], 'Restored parameter/Adam signature differs')
        require(all(type(value['state']['step']) is int and value['gradient'] is None for value in frozen.saved.values()),
                'Expected integer-step, zeroed-gradient recovery state')
        require(all(value['parameter'].dtype == torch.float32 and bool(torch.isfinite(value['parameter']).all().item())
                    and all(bool(torch.isfinite(value['state'][key]).all().item()) for key in ('exp_avg', 'exp_avg_sq'))
                    and bool((value['state']['exp_avg_sq'] >= 0).all().item()) for value in frozen.saved.values()),
                'Nonfinite/invalid original model or Adam moments')
        require(trainer.model.gaussians.thermal_dc.shape[1:] == (1, 3), 'Unexpected IR head')
        def other_state():
            return {'sampler': vars(trainer.train_sampler.id_sampler), 'density': trainer.model.gaussians.densification_info,
                    'thermal': trainer.thermal_targets, 'count': trainer.model.num_iterations_trained,
                    'sh_degree': trainer.model.gaussians.active_sh_degree, 'sh_bases': trainer.model.gaussians.active_sh_bases,
                    'model_modes': {name: module.training for name, module in trainer.model.named_modules()},
                    'model_parameter_object_ids': {name: id(parameter) for name, parameter in trainer.model.named_parameters()},
                    'loss_counters': [(item._running_sum, item._num_iters)
                                     for item in trainer.loss.loss_metrics + trainer.loss.quality_metrics]}
        other_hash = base.tree_hash(other_state())
        result.update(frozen_parameter_optimizer_sha256=frozen.signature, frozen_rng_sha256=rng_hash,
                      other_trainer_state_sha256=other_hash, observer_selection=metadata['observer_selection'])
        result['optimizer_before'] = {name: {'group': value['group'], 'step': value['state']['step'],
                    'first_moment': tensor_stats(value['state']['exp_avg'], torch),
                    'second_moment': tensor_stats(value['state']['exp_avg_sq'], torch)}
                    for name, value in frozen.saved.items()}
        # Inputs are selected training images only. Existing thermal tensor came from the trusted training snapshot.
        region_masks, gradient_error = base.fixed_region_functions()
        targets = {}
        for index in selected:
            require(views[index].frame_idx == index and views[index].alpha is None, 'View index/alpha differs')
            frame = metadata['selected_training_metadata'][str(index)]
            for kind in ('rgb', 'thermal'):
                path = Path(frame[kind])
                if not path.is_absolute():
                    path = MANIFEST.parent / kind / path
                image_hashes[str(path.resolve())] = sha(path)
                with Image.open(path) as opened:
                    require(opened.size == (320, 240), 'Unexpected training input image size')
                    pixels = torch.from_numpy(np.array(opened.convert('RGB'), dtype=np.uint8)).permute(2, 0, 1)
                if kind == 'rgb':
                    gt = views[index].rgb.detach().cpu()
                    require(torch.equal(gt, pixels.float().div(255.)), 'RGB preload differs from frozen path')
                else:
                    require(torch.equal(pixels, trainer.thermal_targets[index].cpu()), 'IR snapshot target differs from frozen path')
                    thermal = pixels.permute(1, 2, 0).numpy().astype(np.float32) / 255.
            if index in observers:
                gt_array = gt.permute(1, 2, 0).numpy()
                mask = region_masks(gt_array, thermal)['dark_thermal_structure']
                targets[index] = {'gt': gt_array, 'mask': mask,
                                  'gradient_samples': gradient_error(gt_array, gt_array, mask)['gradient_samples']}
        write_new(out / 'input_image_sha256.json', image_hashes)
        backend, native = moment.load_backend(), moment.native_backend()
        numerical_bindings = metadata['numerical_gate_bindings']
        for module in (backend, native):
            path = str(Path(module.__file__).resolve())
            require(path in numerical_bindings and sha(path) == numerical_bindings[path], 'Loaded kernel is not numerical-gate kernel')
        native_binaries = {str(Path(module.__file__).resolve()): sha(module.__file__)
                 for name, module in sys.modules.copy().items() if getattr(module, '__file__', None)
                 and Path(module.__file__).suffix.lower() in ('.pyd', '.so', '.dll')
                 and ('FasterGS4D' in name or 'ssim' in name.lower() or 'moment_coupling' in name)}
        for path, digest in snapshot_binding['native_binary_sha256'].items():
            canonical = str(Path(path).resolve())
            require(native_binaries.get(canonical) == digest, f'Loaded historical raster/Adam/SSIM binary differs: {path}')
        result['native_binary_sha256'] = native_binaries
        result['new_backend'] = moment.backend_metadata()
        require(result['new_backend'] == gate['gpu']['backend'], 'Loaded backend/runtime identity differs from numerical gate')
        result['runtime'] = {'python': sys.version, 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
                             'gpu': torch.cuda.get_device_name(), 'gpu_allocated_before_calibration': torch.cuda.memory_allocated()}
        view_settings = {str(index): {'w2c': views[index].w2c, 'position': views[index].position,
                      'timestamp': views[index].timestamp, 'background': views[index].camera.background_color,
                      'width': views[index].camera.width, 'height': views[index].camera.height,
                      'focal_x': views[index].camera.focal_x, 'focal_y': views[index].camera.focal_y,
                      'center_x': views[index].camera.center_x, 'center_y': views[index].camera.center_y,
                      'near': views[index].camera.near_plane, 'far': views[index].camera.far_plane} for index in observers}
        settings_hash = base.tree_hash(view_settings)
        result['view_settings_sha256'] = settings_hash

        @torch.no_grad()
        def measure(label, positions, repeats):
            expected = {name: value.to(device=frozen.parameters[name].device) for name, value in positions.items()}
            frozen.apply_positions(expected)
            records, anchors = [], {}
            for repetition in range(repeats):
                require(all(torch.equal(parameter.view(torch.int32), expected[name].view(torch.int32))
                            for name, parameter in frozen.parameters.items()),
                        f'Parameter mutation before observing {label}')
                base.put_rng(saved_rng)
                frames = {}
                for index in observers:
                    view = views[index]
                    prediction, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color)
                    require(bool(torch.isfinite(prediction).all().item()), f'Nonfinite render: {label}')
                    image = prediction.detach().cpu()
                    if repetition == 0:
                        anchors[index] = image.clone()
                    frame = {'native_rgb_loss': base.native_loss(prediction, view.rgb).item(),
                             **gradient_error(image.permute(1, 2, 0).numpy(), targets[index]['gt'], targets[index]['mask']),
                             'difference_from_first': repeat.image_difference(image, anchors[index])}
                    require(frame['gradient_samples'] == targets[index]['gradient_samples'] > 0 and math.isfinite(frame['native_rgb_loss'])
                            and math.isfinite(frame['gradient_MAE']), 'Invalid observer scalar/ROI')
                    frames[str(index)] = frame
                require(base.tree_hash(base.get_rng()) == rng_hash, f'RNG consumed during {label}')
                require(all(torch.equal(parameter.view(torch.int32), expected[name].view(torch.int32))
                            for name, parameter in frozen.parameters.items()),
                        f'Rendering changed parameters: {label}')
                require(base.tree_hash(view_settings) == settings_hash, 'Observer camera settings changed')
                records.append({'repeat': repetition, 'frames': frames, 'aggregate': repeat.aggregate(frames), 'rng_exact': True})
            return {'label': label, 'records': records}

        theta0 = {name: value['parameter'] for name, value in frozen.saved.items()}
        result['theta0_calibration'] = measure('theta0', theta0, 16)
        frozen.restore(verify=True)
        require(base.tree_hash(other_state()) == other_hash, 'Calibration changed trainer/density state')
        base.write_json(out / 'partial_result.json', result)
        for number, indices in enumerate(batches):
            previous_gradients = None
            batch_result = {'batch': number, 'rgb_indices': indices, 'thermal_index': indices[0], 'gradient_generations': []}
            result['conditions'].append(batch_result)
            for generation in range(2):
                print(f'Moment diagnostic snapshot {args.iteration}, batch {number + 1}/8, gradient generation {generation + 1}/2', flush=True)
                row = {'generation': generation, 'building_states': True, 'states': {}, 'updates': {}}
                batch_result['gradient_generations'].append(row)
                bundle, total, rgb, task_cpu, gradient_record = gradient_generation(
                        trainer, views, indices, frozen, saved_rng, moment, base)
                row['gradient_diagnostics'] = gradient_record
                require(gradient_record['rng_after_backward_sha256'] == rng_hash, 'Gradient generation changed RNG')
                if generation == 0:
                    previous_gradients = task_cpu
                else:
                    row['comparison_with_first_gradient_generation'] = compare_gradient_generations(previous_gradients, task_cpu, base)
                positions = {}
                for mode in ('native_joint', 'joint_control', 'sumsq', 'noncancel'):
                    positions[mode], row['updates'][mode] = take_step(mode, total, bundle, frozen, moment, base)
                    row['updates'][mode]['shared_linear_proxies_at_theta0'] = {}
                    for name in SHARED:
                        gradient_rgb = task_cpu[name]['rgb']
                        delta = positions[mode][name].double() - frozen.saved[name]['parameter'].double()
                        extra = positions[mode][name].double() - positions['native_joint'][name].double()
                        row['updates'][mode]['shared_linear_proxies_at_theta0'][name] = {
                            'rgb_gradient_dot_full_displacement': base.dot64(gradient_rgb, delta),
                            'rgb_gradient_dot_extra_displacement_vs_native_joint': base.dot64(gradient_rgb, extra),
                            'scope': 'gradient batch at theta0, not observer or finite image response'}
                    if mode != 'native_joint':
                        native_signatures = row['updates']['native_joint']['state_component_sha256']
                        current_signatures = row['updates'][mode]['state_component_sha256']
                        require(all(current_signatures[name] == native_signatures[name] for name in PRIVATE),
                                f'Private heads differ from native joint: {mode}')
                        require(all(current_signatures[name]['first_moment'] == native_signatures[name]['first_moment']
                                    and current_signatures[name]['step'] == native_signatures[name]['step'] for name in SHARED),
                                f'Numerator moment or step changed: {mode}')
                        if mode == 'joint_control':
                            require(current_signatures == native_signatures, 'Actual model joint_control is not native bitwise equal')
                            row['joint_control_actual_model_native_bitwise'] = True
                    base.write_json(out / 'partial_result.json', result)
                for mode in ('sumsq', 'noncancel'):
                    positions['dose_' + mode], row['updates']['dose_' + mode] = construct_dose(
                            positions[mode], positions['native_joint'], frozen, base)
                positions['rgb_only'], row['updates']['rgb_only'] = take_step('rgb_only', rgb, bundle, frozen, moment, base)
                require(row['updates']['rgb_only']['state_fields']['thermal_dc']['step_before'] ==
                        row['updates']['rgb_only']['state_fields']['thermal_dc']['step_after'], 'RGB-only advanced thermal private history')
                del bundle, total, rgb, task_cpu
                frozen.restore(verify=True)  # Every forward counterfactual now has the same unused optimizer S.
                row['moments_during_forward_observation'] = 'original frozen S; renderer does not read optimizer; actual alternative moment states recorded above'
                row['building_states'] = False
                for label in STATE_ORDER:
                    state = 'native_joint' if label in REFERENCE_LABELS else label
                    row['states'][label] = measure(label, positions[state], 4)
                references = [row['states'][label] for label in REFERENCE_LABELS]
                row['comparisons'] = {}
                for mode in ('joint_control', 'sumsq', 'noncancel', 'rgb_only'):
                    row['comparisons'][mode + '_minus_joint'] = compare_states(
                            row['states'][mode], references, result['theta0_calibration'], observers)
                for mode in ('sumsq', 'noncancel'):
                    row['comparisons'][mode + '_minus_dose'] = compare_states(
                            row['states'][mode], references, result['theta0_calibration'], observers,
                            dose=row['states']['dose_' + mode])
                del positions
                frozen.restore(verify=True)
                base.put_rng(saved_rng)
                require(base.tree_hash(other_state()) == other_hash and base.tree_hash(base.get_rng()) == rng_hash,
                        'Condition did not preserve trainer/density/RNG state')
                row['restoration_exact'] = True
                base.write_json(out / 'partial_result.json', result)
            del previous_gradients
        require(len(result['conditions']) == 8 and all(len(row['gradient_generations']) == 2 for row in result['conditions']),
                'Incomplete predefined condition set')
        result['all_predefined_conditions_measured'] = True
    except BaseException as exc:
        error = exc
        result['error'] = {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()}
    finally:
        checks = {}
        try:
            if frozen is not None:
                frozen.restore(verify=True)
                checks['parameter_optimizer_gradient_LR_restored_exactly'] = True
            if saved_rng is not None:
                base.put_rng(saved_rng)
                checks['rng_restored_exactly'] = base.tree_hash(base.get_rng()) == base.tree_hash(saved_rng)
                require(checks['rng_restored_exactly'], 'Final RNG restore failed')
            if other_state is not None and other_hash is not None:
                checks['other_trainer_density_state_exact'] = base.tree_hash(other_state()) == other_hash
                require(checks['other_trainer_density_state_exact'], 'Final trainer/density state differs')
            for label, mapping in (('input_files', hashes), ('input_images', image_hashes), ('native_binaries', native_binaries)):
                checks[label + '_unchanged'] = all(sha(path) == digest for path, digest in mapping.items())
                require(checks[label + '_unchanged'], f'Final {label} changed')
            if hashes:
                checks['current_sources_unchanged'] = tracked_sources() == read_json(args.metadata)['source_sha256']
                require(checks['current_sources_unchanged'], 'Training sources changed during diagnostic')
        except BaseException as restore_error:
            result['restoration_error'] = {'type': type(restore_error).__name__, 'message': str(restore_error),
                                           'traceback': traceback.format_exc()}
            if error is None:
                error = restore_error
        result['final_checks'] = checks
        result['seconds'] = time.monotonic() - started
        result['complete'] = error is None and result.get('all_predefined_conditions_measured') is True
        if frozen is not None and base is not None:
            result['peak_allocated_gib'] = base.torch.cuda.max_memory_allocated() / 2**30
        write_new(out / 'result.json', result)
    if error is not None:
        raise RuntimeError(f'Diagnostic failed; immutable evidence saved in {out}: {error}') from error
    print(json.dumps({'complete': True, 'snapshot_iteration': args.iteration,
                      'gradient_conditions': 16, 'output': str(out), 'seconds': result['seconds']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-metadata', action='store_true')
    mode.add_argument('--cpu-check', action='store_true')
    mode.add_argument('--run', action='store_true', help='Explicit GPU diagnostic, only after numerical gate and frozen metadata')
    parser.add_argument('--iteration', type=int, choices=ITERATIONS)
    parser.add_argument('--metadata', type=Path, default=METADATA)
    parser.add_argument('--gate', type=Path, default=GATE)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.prepare_metadata:
        print(json.dumps(prepare_metadata(args.out or METADATA), indent=2))
    elif args.cpu_check:
        result = cpu_check()
        if args.out:
            require(args.out.resolve().is_relative_to(ROOT / 'reports'), 'CPU report must be inside repository reports')
            write_new(args.out, result)
        print(json.dumps(result, indent=2))
    else:
        if args.iteration is None:
            parser.error('--run requires --iteration')
        run_diagnostic(args)


if __name__ == '__main__':
    main()
