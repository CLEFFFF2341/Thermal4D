"""Phase11 fixed-state target substitution. CPU by default; never train/save models.

--inspect writes byte-bound metadata without torch/image decoding.
--engineering without --gpu only checks CPU bindings; with --gpu checks ONE S.
--run requires --gpu and four complete, identically bound engineering receipts.
Every attempt needs a NEW output directory. A failed S is restarted in full.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import probe_optimizer_response as base

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'reports/PROTOCOL_11_IR_TARGET_RESPONSE.md'
INVENTORY = ROOT / 'reports/ir_target_response_input_inventory.json'
CORRECT = ROOT / 'data/validation/alignment.json'
WRONG = ROOT / 'data/validation_wrongtime/alignment.json'
MAPPING = ROOT / 'reports/phase05_wrongtime_mapping.json'
SELECTION = ROOT / 'reports/moment_coupling_s1_15000/protocol.json'
BATCHES = [[65, 246, 566, 601], [495, 517, 132, 509], [25, 448, 242, 440],
           [157, 27, 430, 628], [553, 388, 406, 277], [225, 244, 466, 153],
           [535, 578, 216, 376], [197, 404, 492, 298]]
OBSERVERS = [80, 240, 402, 564, 79, 241, 401, 563]
STATE_IDS = ('C15', 'C30', 'W15', 'W30')
PRIVATE = ('sh_coefficients_0', 'sh_coefficients_rest', 'thermal_dc')
GROUPS = (*base.SHARED, *PRIVATE)
METRICS = ('native_rgb_loss_mean', 'roi_gradient_MAE_pooled')
EXPECTED_BINARIES = {
    str(Path('E:/ThermalGS/FasterGS4D_IR/.conda/nerficg/Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd')):
        'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042',
    str(Path('E:/ThermalGS/FasterGS4D_IR/.conda/nerficg/Lib/site-packages/fused_ssim_cuda.cp311-win_amd64.pyd')):
        'e501a5bdbe5075b1c7385ea80a5e1e0505edbfeb77e3a4067749a6805c0d017d',
}
BOUND_SHA = {
    str(PROTOCOL): '1963c2a367803fd07b18dd5c0796347a05bb7d7da85d4f4fae76912a8fe8168d',
    str(INVENTORY): '098390752078e1ea0126fa36222536fdc9e669691f71aafd695ee5727ea50816',
    str(CORRECT): 'efcd9e60652582b20c9937fca278b347aa9cbd6a58347d011820b7be2a20582b',
    str(WRONG): '04913fc130737d0efa59a718230dcf822d3e66df50e1737be356f5a9eb0b37ad',
    str(MAPPING): '21b337866fef65efff3de9d9b325b90b0f731dee12c8206daf03cd85a71ae0d1',
    str(SELECTION): 'e3b6eee120e21c13dd3388719201211a2b7ef131750a2bfc43a64a0b624c9e2d',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write('\n')


def new_output(path):
    out = Path(path).resolve()
    require(out.is_relative_to(ROOT / 'reports'), 'Output must be below research reports/')
    require(not out.exists(), 'Never overwrite evidence; restart the whole S in a new directory')
    out.mkdir(parents=True, exist_ok=False)
    return out


def file_map(paths):
    return {str(Path(path).resolve()): base.sha256(path) for path in paths}


def check_files(bindings):
    for path, digest in bindings.items():
        require(Path(path).is_file() and base.sha256(path) == digest, f'Input changed: {path}')


def frame_path(manifest, row, kind):
    entry = read_json(manifest)['train'][row][kind]
    path = Path(entry)
    return (path if path.is_absolute() else manifest.parent / kind / path).resolve()


def inspect_inputs():
    """Only metadata and bytes, including image bytes; never decode pixels."""
    check_files(BOUND_SHA)
    check_files(EXPECTED_BINARIES)
    require(PROTOCOL.is_file(), 'Canonical Phase11 protocol must exist before metadata preparation')
    require('DRAFT' not in PROTOCOL.name, 'A draft cannot activate the diagnostic')
    selection, correct, wrong, mapping = map(read_json, (SELECTION, CORRECT, WRONG, MAPPING))
    require(selection['rgb_batches'] == BATCHES and selection['observer_indices'] == OBSERVERS,
            'Fixed07 selection changed')
    require(len(correct['train']) == len(wrong['train']) == 644, 'Wrong train count')
    require((correct['width'], correct['height']) == (wrong['width'], wrong['height']) == (320, 240),
            'Wrong input resolution')
    rows = {row['source_row']: row for row in mapping['rows']}
    require(set(rows) == set(range(644)), 'Mapping incomplete')
    selected = [i for batch in BATCHES for i in batch] + OBSERVERS
    for i in range(644):
        require({k: v for k, v in correct['train'][i].items() if k != 'thermal'} ==
                {k: v for k, v in wrong['train'][i].items() if k != 'thermal'}, 'RGB/camera metadata changed')
        row = rows[i]
        require(wrong['train'][i]['thermal'] == row['assigned_thermal'] ==
                correct['train'][row['target_train_row']]['thermal'], 'Target identity mismatch')
    all_targets = {rows[i]['target_train_row'] for batch in BATCHES for i in batch}
    active_sources = [batch[0] for batch in BATCHES]
    active_targets = [rows[i]['target_train_row'] for i in active_sources]
    require(active_targets == [387, 173, 347, 479, 231, 547, 213, 519], 'First-slot mapping changed')
    require(not set(OBSERVERS) & set(selected[:32]), 'Observer overlaps RGB input')
    require(not set(OBSERVERS) & set(active_targets), 'Observer overlaps actual IR target')
    require(set(OBSERVERS) & all_targets == {564} and rows[242]['target_train_row'] == 564,
            'Expected full32 hypothetical overlap changed')
    image_roles = {}
    def add_image(path, role):
        image_roles.setdefault(str(path), []).append(role)
    for i in selected:
        add_image(frame_path(CORRECT, i, 'rgb'), f'rgb_train_row_{i}')
    targets = {}
    for i in active_sources:
        c, w = frame_path(CORRECT, i, 'thermal'), frame_path(WRONG, i, 'thermal')
        add_image(c, f'correct_first_IR_{i}')
        add_image(w, f'wrong_first_IR_{i}')
        targets[str(i)] = {'source_row': i, 'wrong_target_train_row': rows[i]['target_train_row'],
                           'correct_path': str(c), 'wrong_path': str(w)}
    observer_targets = {}
    for i in OBSERVERS:
        path = frame_path(CORRECT, i, 'thermal')
        add_image(path, f'correct_observer_IR_{i}')
        observer_targets[str(i)] = str(path)
    inventory = read_json(INVENTORY)
    states = {}
    protected = [PROTOCOL, INVENTORY, CORRECT, WRONG, MAPPING, SELECTION, Path(__file__),
                 Path(base.__file__), ROOT / 'deployment/evaluate.py']
    protected.extend(Path(path) for path in EXPECTED_BINARIES)
    plan = ROOT / 'reports/IR_TARGET_RESPONSE_ENGINEERING_PLAN.md'
    require(plan.is_file(), 'Engineering plan must exist before binding metadata')
    protected.append(plan)
    sources = subprocess.check_output(['git', 'ls-files', 'src'], cwd=ROOT, text=True).splitlines()
    protected.extend(ROOT / name for name in sources)
    for state_id, item in zip(STATE_IDS, inventory['files'], strict=True):
        expected_name = 'val_shape_raw_ir_s0' if state_id[0] == 'C' else 'val_shape_raw_wrongtime_s0'
        iteration = 15000 if state_id.endswith('15') else 30000
        require(item['run'] == expected_name and item['intended_iteration'] == iteration, 'Inventory order changed')
        snapshot, config = Path(item['path']), Path(item['config_path'])
        run_path = ROOT / 'reports' / expected_name / 'run.json'
        require(snapshot.is_relative_to(ROOT / 'output') and snapshot.suffix == '.resume', 'Untrusted snapshot path')
        require(snapshot.stat().st_size == item['bytes'] and base.sha256(snapshot) == item['sha256'], 'Snapshot bytes changed')
        require(base.sha256(config) == item['config_sha256'] and base.sha256(run_path) == item['run_report_sha256'],
                'Historical config/run binding changed')
        states[state_id] = {**item, 'state_id': state_id, 'config': str(config.resolve()),
                            'manifest': str((CORRECT if state_id[0] == 'C' else WRONG).resolve())}
        protected.extend((snapshot, config, run_path))
    result = {'schema': 'ir_target_response.metadata.v1', 'states': states,
              'protocol_sha256': base.sha256(PROTOCOL), 'rgb_batches': BATCHES, 'observer_indices': OBSERVERS,
              'first_ir_targets': targets, 'observer_correct_ir_paths': observer_targets,
              'rgb_paths': {str(i): str(frame_path(CORRECT, i, 'rgb')) for i in selected},
              'image_roles': image_roles, 'image_sha256': file_map(image_roles),
              'expected_native_binary_sha256': EXPECTED_BINARIES,
              'protected_sha256': file_map(protected),
              'overlap': {'observer_rgb_source': [], 'observer_active_wrong_target': [],
                          'observer_all32_hypothetical_wrong_target': [564], 'source242_target': 564},
              'scope': {'images_decoded': False, 'torch_loaded': False, 'gpu_used': False,
                        'actual_recovery_validated': False, 'training_authorized': False},
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}
    check_files(result['protected_sha256'])
    check_files(result['image_sha256'])
    return result


def validate_metadata(path):
    metadata = read_json(path)
    require(metadata['schema'] == 'ir_target_response.metadata.v1', 'Wrong metadata schema')
    require(list(metadata['states']) == list(STATE_IDS), 'All four ordered states required')
    require(metadata['rgb_batches'] == BATCHES and metadata['observer_indices'] == OBSERVERS, 'Selection changed')
    require(metadata['protocol_sha256'] == base.sha256(PROTOCOL), 'Protocol changed')
    check_files(BOUND_SHA)
    require(metadata['expected_native_binary_sha256'] == EXPECTED_BINARIES, 'Native binary declaration changed')
    check_files(EXPECTED_BINARIES)
    check_files(metadata['protected_sha256'])
    check_files(metadata['image_sha256'])
    return metadata


def scalar_stats(values):
    require(values and all(math.isfinite(v) for v in values), 'Invalid scalar series')
    return {'count': len(values), 'mean': math.fsum(values) / len(values),
            'min': min(values), 'max': max(values), 'range': max(values) - min(values)}


def aggregate(frames):
    values = list(frames.values())
    count = sum(row['gradient_samples'] for row in values)
    require(count > 0 and all(row['gradient_samples'] > 0 for row in values), 'Empty observer ROI')
    total = math.fsum(row['gradient_abs_error_sum'] for row in values)
    return {'native_rgb_loss_mean': math.fsum(row['native_rgb_loss'] for row in values) / len(values),
            'roi_gradient_MAE_pooled': total / count, 'roi_gradient_abs_error_sum': total,
            'roi_gradient_samples': count}


def series(state, metric, observer=None):
    key = 'native_rgb_loss' if metric == METRICS[0] else 'gradient_MAE'
    return [row['aggregate'][metric] if observer is None else row['frames'][str(observer)][key]
            for row in state['records']]


def compare_states(states, calibration):
    """Fully specified descriptive07 rule; no inference across j/S/batch."""
    answer = {}
    for contrast, ak, bk in [('correct_minus_rgb', 'C', 'R'), ('wrong_minus_rgb', 'W', 'R'),
                            ('correct_minus_wrong', 'C', 'W')]:
        result = {'aggregate': {}, 'per_observer': {}}
        for observer in [None, *OBSERVERS]:
            target = result['aggregate'] if observer is None else result['per_observer'].setdefault(str(observer), {})
            for metric in METRICS:
                blocks = [series(states[key], metric, observer) for key in ('R_pre', 'R_mid', 'R_post')]
                rgb = scalar_stats([v for block in blocks for v in block])
                a = scalar_stats(series(states[ak], metric, observer))
                b = rgb if bk == 'R' else scalar_stats(series(states[bk], metric, observer))
                components = {'theta0_16_range': scalar_stats(series(calibration, metric, observer))['range'],
                              'A_range': a['range'], 'B_range': b['range'],
                              'rgb_reference_12_range': rgb['range'],
                              'rgb_reference_block_mean_range': scalar_stats([scalar_stats(x)['mean'] for x in blocks])['range']}
                e = max(components.values())
                delta = a['mean'] - b['mean']
                span = [a['min'] - b['max'], a['max'] - b['min']]
                resolved = (span[0] > 0 or span[1] < 0) and abs(delta) > 10 * e
                target[metric] = {'A': a, 'B': b, 'signed_mean_difference': delta,
                                  'observed_difference_range': span, 'empirical_noise_components': components,
                                  'empirical_noise_e': e, 'ten_times_e': 10 * e,
                                  'zero_fluctuation_observed': e == 0,
                                  'descriptive_label': ('decrease' if delta < 0 else 'increase') if resolved else 'unresolved',
                                  'is_significance_test': False, 'training_eligibility': False}
        answer[contrast] = result
    return answer


def cpu_checks():
    def state(value, repeats):
        frames = {str(i): {'native_rgb_loss': value, 'gradient_MAE': value,
                          'gradient_abs_error_sum': value * (i + 1), 'gradient_samples': i + 1} for i in OBSERVERS}
        return {'records': [{'repeat': r, 'frames': copy.deepcopy(frames), 'aggregate': aggregate(frames)}
                            for r in range(repeats)]}
    states = {key: state(4., 4) for key in ('R_pre', 'R_mid', 'R_post')}
    states.update(C=state(2., 4), W=state(3., 4))
    calibration = state(1., 16)
    compared = compare_states(states, calibration)
    require(all(row['aggregate'][METRICS[0]]['descriptive_label'] == 'decrease' for row in compared.values()),
            'Zero-e synthetic direction incorrect')
    calibration['records'][-1]['aggregate'][METRICS[0]] += .125
    states['C'] = state(2.75, 4)
    row = compare_states(states, calibration)['correct_minus_rgb']['aggregate'][METRICS[0]]
    require(row['empirical_noise_e'] == .125 and row['descriptive_label'] == 'unresolved', 'Strict10e equality failed')
    states['R_post'] = state(5., 4)
    row = compare_states(states, calibration)['correct_minus_wrong']['aggregate'][METRICS[0]]
    require(row['empirical_noise_components']['rgb_reference_12_range'] == 1. and
            row['empirical_noise_components']['rgb_reference_block_mean_range'] == 1., 'C-W omitted reference drift')
    pooled = aggregate({'a': {'native_rgb_loss': 1., 'gradient_samples': 1, 'gradient_abs_error_sum': 1.},
                        'b': {'native_rgb_loss': 3., 'gradient_samples': 3, 'gradient_abs_error_sum': 0.}})
    require(pooled['roi_gradient_MAE_pooled'] == .25 and pooled['native_rgb_loss_mean'] == 2., 'Pooling incorrect')
    require('torch' not in sys.modules and 'PIL.Image' not in sys.modules, 'CPU preparation imported pixel/GPU runtime')
    return {'passed': True, 'checks': ['zero_e', 'strict_10e_equality', 'C_W_RGB_drift', 'pooled_sufficient_statistics'],
            'torch_loaded': False, 'gpu_used': False, 'actual_recovery_validated': False}


def plain(value):
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value) or isinstance(value, np.ndarray):
        return value
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, '__dict__'):
        return {'class': type(value).__module__ + '.' + type(value).__name__, 'fields': plain(vars(value))}
    raise TypeError(f'Unsupported mutable state: {type(value)}')


def restore_value(live, saved):
    """In-place restoration preserves existing cache/tensor/container identities."""
    if torch.is_tensor(saved):
        require(torch.is_tensor(live) and live.shape == saved.shape and live.dtype == saved.dtype,
                'Mutable tensor identity/layout changed')
        with torch.no_grad():
            live.copy_(saved)
        return live
    if isinstance(saved, np.ndarray):
        require(isinstance(live, np.ndarray) and live.shape == saved.shape and live.dtype == saved.dtype,
                'Mutable numpy layout changed')
        np.copyto(live, saved)
        return live
    if isinstance(saved, dict):
        require(isinstance(live, dict), 'Mutable dict type changed')
        for key in list(live):
            if key not in saved:
                del live[key]
        for key, value in saved.items():
            live[key] = restore_value(live[key], value) if key in live else copy.deepcopy(value)
        return live
    if isinstance(saved, list):
        require(isinstance(live, list) and len(live) == len(saved), 'Mutable list layout changed')
        live[:] = [restore_value(x, y) for x, y in zip(live, saved, strict=True)]
        return live
    if isinstance(saved, tuple):
        return tuple(restore_value(x, y) for x, y in zip(live, saved, strict=True))
    if hasattr(saved, '__dict__'):
        require(type(live) is type(saved), 'Mutable object type changed')
        restore_value(vars(live), vars(saved))
        return live
    return copy.deepcopy(saved)


class OtherState:
    """Explicit real trainer/cache fields in addition to base.FrozenOptimizer."""
    def __init__(self, trainer, views, frozen):
        self.trainer, self.views, self.frozen = trainer, views, frozen
        self.bindings = []
        def bind(obj, names, prefix):
            for name in names:
                require(hasattr(obj, name), f'Missing restored field: {prefix}.{name}')
                self.bindings.append((obj, name, f'{prefix}.{name}', base.cpu_clone(getattr(obj, name))))
        gaussians, sampler = trainer.model.gaussians, trainer.train_sampler
        bind(trainer, ['thermal_targets', 'requires_empty_cache'], 'trainer')
        audits = [name for name in vars(trainer) if name.endswith('_audit')]
        require('shape_topology_audit' in audits, 'Phase10 shape audit missing')
        bind(trainer, audits, 'trainer')
        bind(trainer, ['DENSIFICATION_SHAPE_MODE', 'DENSIFICATION_SHAPE_AUDIT', 'THERMAL_WEIGHT',
                       'THERMAL_BATCH_MODE', 'THERMAL_PROJECT', 'THERMAL_DYNAMIC', 'GUIDANCE_MODE'], 'trainer_config')
        bind(sampler, ['mode', 'img_samplers'], 'sampler')
        require(sampler.img_samplers is None, 'Unexpected pixel sampler')
        bind(sampler.id_sampler, list(vars(sampler.id_sampler)), 'id_sampler')
        bind(gaussians, ['_densification_info', 'active_sh_degree', 'active_sh_bases', 'max_sh_degree',
                         'percent_dense', 'training_cameras_extent', 'lr_spatial_means_scheduler'], 'gaussians')
        bind(trainer.model, ['num_iterations_trained'], 'model')
        bind(trainer.loss, ['activate_logging'], 'loss')
        for number, item in enumerate(trainer.loss.loss_metrics + trainer.loss.quality_metrics):
            fields = [key for key in vars(item) if key != 'metric_func']
            bind(item, fields, f'loss_metric_{number}')
        for name, module in trainer.named_modules():
            bind(module, ['training'], f'module_{name}')
        for index, view in views.items():
            bind(view, ['_c2w', 'timestamp', 'frame_idx', 'global_frame_idx', 'camera_index'], f'view_{index}')
            bind(view._rgb, ['_data'], f'rgb_cache_{index}')
        self.rng = base.cpu_clone(base.get_rng())
        self.rng_hash = base.tree_hash(self.rng)
        self.signature = base.tree_hash(self.capture())
        self.non_gradient_optimizer_hash = base.tree_hash({name: {key: value for key, value in row.items() if key != 'gradient'}
                                                          for name, row in frozen.saved.items()})
        self.objects = {'trainer': trainer, 'model': trainer.model, 'renderer': trainer.renderer,
                        'gaussians': gaussians, 'sampler': sampler, 'id_sampler': sampler.id_sampler,
                        'optimizer': frozen.optimizer, 'groups': frozen.optimizer.param_groups}
        self.group_objects = list(frozen.groups)
        self.param_requirements = {name: (p, p.device, p.dtype, p.requires_grad) for name, p in frozen.parameters.items()}
        self.camera_signature = base.tree_hash(self.camera_state())
        self.camera_saved = {id(view.camera): (view.camera, copy.deepcopy(vars(view.camera))) for view in views.values()}
        self.immutable_inputs, self.immutable_saved, self.immutable_input_hash = None, None, None

    def bind_immutable_inputs(self, inputs):
        require(self.immutable_inputs is None, 'Input bindings already frozen')
        self.immutable_inputs = inputs
        self.immutable_saved = base.cpu_clone(inputs)
        self.immutable_input_hash = base.tree_hash(inputs)

    def capture(self):
        return {label: plain(getattr(obj, name)) for obj, name, label, _ in self.bindings}

    def camera_state(self):
        return {str(i): {'c2w': v.c2w_numpy, 'timestamp': v.timestamp, 'camera': plain(vars(v.camera)),
                         'frame_idx': v.frame_idx, 'global_frame_idx': v.global_frame_idx}
                for i, v in self.views.items()}

    def aliases(self):
        t, f, g = self.trainer, self.frozen, self.trainer.model.gaussians
        require(t.model is self.objects['model'] and t.renderer is self.objects['renderer'] and
                t.renderer.model is t.model and g is self.objects['gaussians'], 'Model/renderer alias changed')
        require(t.train_sampler is self.objects['sampler'] and t.train_sampler.id_sampler is self.objects['id_sampler'],
                'Sampler identity changed')
        require(g.optimizer is f.optimizer is self.objects['optimizer'] and
                f.optimizer.param_groups is self.objects['groups'], 'Optimizer/group-list identity changed')
        require(len(f.optimizer.param_groups) == len(self.group_objects), 'Group count changed')
        for group, original in zip(f.optimizer.param_groups, self.group_objects, strict=True):
            require(group is original, 'Group object/order changed')
            name, p = group['name'], group['params'][0]
            saved, device, dtype, requires_grad = self.param_requirements[name]
            require(p is saved and p.device == device and p.dtype == dtype and p.requires_grad == requires_grad,
                    'Parameter identity/layout changed')
            require(p is getattr(g, name if name == 'thermal_dc' else '_' + name), 'Model/optimizer parameter alias changed')
            require(type(f.optimizer.state[p]['step']) is int, 'Native step is no longer Python int')

    def verify(self, *, optimizer=True):
        self.aliases()
        require(base.tree_hash(self.capture()) == self.signature, 'Other trainer/cache state changed')
        require(base.tree_hash(self.camera_state()) == self.camera_signature, 'Camera/view settings changed')
        require(base.tree_hash(base.get_rng()) == self.rng_hash, 'RNG changed')
        if self.immutable_inputs is not None:
            require(base.tree_hash(self.immutable_inputs) == self.immutable_input_hash, 'Decoded target/observer ROI changed')
        if optimizer:
            require(base.tree_hash(self.frozen.capture()) == self.frozen.signature, 'Parameter/Adam/gradient changed')

    def verify_gradient_only_changed(self):
        self.verify(optimizer=False)
        actual = {name: {key: value for key, value in row.items() if key != 'gradient'}
                  for name, row in self.frozen.capture().items()}
        require(base.tree_hash(actual) == self.non_gradient_optimizer_hash,
                'Backward changed parameter/Adam/group state beyond allowed gradients')

    def restore(self):
        # Detect unexpected mutations before restoring; restoration must not hide them.
        failure = None
        try:
            self.verify(optimizer=False)
        except BaseException as caught:
            failure = caught
        self.aliases()
        self.frozen.restore(verify=False)  # self.verify below performs the complete final hash once.
        for obj, name, _, saved in self.bindings:
            setattr(obj, name, restore_value(getattr(obj, name), saved))
        for camera, fields in self.camera_saved.values():
            restore_value(vars(camera), fields)
        if self.immutable_inputs is not None:
            restore_value(self.immutable_inputs, self.immutable_saved)
        base.put_rng(self.rng)
        self.verify()
        if failure is not None:
            raise ValueError('Unexpected non-optimizer mutation detected before restoration; S restored') from failure


def tensor_stats(value):
    if value is None:
        return {'unused': True}
    flat = value.detach().reshape(-1)
    total, maximum, nonzero = 0., 0., 0
    for start in range(0, flat.numel(), 1048576):
        chunk = flat[start:start + 1048576].double()
        require(bool(torch.isfinite(chunk).all().item()), 'Nonfinite tensor')
        total += (chunk * chunk).sum().item()
        if chunk.numel():
            maximum = max(maximum, chunk.abs().max().item())
            nonzero += (chunk != 0).sum().item()
    return {'unused': False, 'elements': flat.numel(), 'l2': math.sqrt(total), 'max_abs': maximum,
            'nonzero': nonzero, 'fingerprint': base.fingerprint(value)}


def delta_stats(a, b):
    require(a.shape == b.shape and a.dtype == b.dtype == torch.float32, 'Parameter layout mismatch')
    # CPU float64 difference of actual written values, no proposed LR*g proxy.
    delta = a.double() - b.double()
    result = tensor_stats(delta)
    if a.ndim == 2 and a.shape[1] in (1, 3):
        result['coordinate_signed_mean'] = delta.mean(0).tolist()
        result['coordinate_max_abs'] = delta.abs().amax(0).tolist()
        result['coordinate_l2'] = delta.square().sum(0).sqrt().tolist()
    return result


def load_state(metadata, state_id, ownership):
    import Framework
    from Implementations import Datasets, Methods
    from PIL import Image
    item = metadata['states'][state_id]
    Framework.setup(config_path=Path(item['config']), require_custom_config=True)
    cfg = Framework.config
    require(cfg.GLOBAL.RANDOM_SEED == 0 and Path(cfg.DATASET.PATH).resolve() == Path(item['manifest']).parent.resolve(),
            'Wrong config seed/data')
    dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
    require(len(dataset.data['train']) == 644, 'Dataset train rows changed')
    dataset.data['test'], dataset.data['val'] = [], []
    selected = [i for batch in BATCHES for i in batch] + OBSERVERS
    views = {i: dataset.data['train'][i] for i in selected}
    dataset.data['train'] = [views[i] for i in selected]
    # Preserve original frame_idx on the40 surviving descriptors; sampler is never invoked.
    for index, view in views.items():
        path = Path(view._rgb.path).resolve()
        require(str(path) == metadata['rgb_paths'][str(index)] and
                base.sha256(path) == metadata['image_sha256'][str(path)], 'RGB descriptor path outside fixed whitelist')
        view._rgb.prefetch(True)
    Methods.import_method(cfg.GLOBAL.METHOD_TYPE)
    from Methods.FasterGS4D.Recovery import prepare_restored_trainer, restore_rng
    from Methods.FasterGS4D.FasterGS4DCudaBackend import FusedAdam
    bundle = torch.load(item['path'], weights_only=False)
    require(bundle['version'] == 1 and bundle['next_iteration'] == item['intended_iteration'], 'Wrong bundle version/iteration')
    require(bundle['config_sha256'] == item['config_sha256'] and
            bundle['manifest_sha256'] == base.sha256(item['manifest']), 'Recovery input identity changed')
    step_conversions = {}
    original_optimizer = bundle['trainer'].model.gaussians.optimizer
    require(original_optimizer is not None, 'Post-cleanup state has no optimizer')
    for group in original_optimizer.param_groups:
        p = group['params'][0]
        require(p in original_optimizer.state, 'Missing initialized optimizer state')
        step = original_optimizer.state[p].get('step')
        value = step.item() if torch.is_tensor(step) and step.numel() == 1 else step
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0 and int(value) == value,
                'Native step must be finite, scalar, nonnegative and exactly integral before normalization')
        step_conversions[group['name']] = {'loaded_type': str(type(step)), 'exact_integer': int(value)}
    trainer = prepare_restored_trainer(bundle)
    require(trainer.model.model_name == item['run'] and trainer.model.num_iterations_trained == item['intended_iteration'],
            'Wrong model identity')
    require(trainer.NUM_ITERATIONS == 30000 and trainer.BATCH_SIZE == 4 and trainer.THERMAL_WEIGHT == .1 and
            trainer.THERMAL_BATCH_MODE == 'first', 'Training budget/schedule differs')
    require(trainer.GUIDANCE_MODE == 'none' and not trainer.THERMAL_PROJECT and not trainer.THERMAL_DYNAMIC and
            getattr(trainer, 'MOMENT_MODE', 'native') == 'native' and trainer.DENSIFICATION_SHAPE_MODE == 'raw', 'Unsupported history')
    require(trainer.DENSIFICATION_SHAPE_AUDIT is True, 'Expected audited raw history')
    audit, iteration = trainer.shape_topology_audit, item['intended_iteration']
    require(audit['mode'] == 'raw' and audit['enabled'] is True and audit['complete'] is False and not audit['failures'] and
            audit['completed_steps'] == iteration and audit['last_completed_iteration'] == iteration - 1,
            'Shape audit is not the expected pre-cleanup complete-state boundary')
    require(audit['rgb_view_observations'] == 4 * iteration and audit['ir_view_observations'] == iteration and
            audit['phase_counts'] == {'rgb': 4 * iteration, 'ir': iteration} and audit['thermal_batch_mode'] == 'first' and
            audit['thermal_weight'] == .1 and audit['max_step_coefficient_error'] == 0., 'Shape observation accounting changed')
    require([event['iteration'] for event in audit['density_events']] == list(range(600, 14901, 100)) and
            all(event['complete'] for event in audit['density_events']), 'Shape density event history changed')
    require(trainer.LOSS.LAMBDA_L1 == .8 and trainer.LOSS.LAMBDA_DSSIM == .2 and not trainer.RUN_VALIDATION and
            not trainer.USE_RANDOM_BACKGROUND_COLOR and not trainer.DATA.PRECOMPUTE_RAYS and trainer.DATA.FIELDS == ['rgb'],
            'Unsupported loss/input settings')
    require(trainer.research_launch['config_sha256'] == item['config_sha256'], 'Launch config binding differs')
    for name, digest in trainer.research_launch['source_hashes'].items():
        require(base.sha256(ROOT / name) == digest, f'Historical source drift requires review: {name}')
    restore_rng(bundle)
    frozen = base.FrozenOptimizer(trainer.model.gaussians.optimizer)
    require(isinstance(frozen.optimizer, FusedAdam), 'Expected installed native FusedAdam')
    require(set(frozen.names) == set(GROUPS) and set(frozen.parameters.values()) == set(trainer.model.parameters()) and
            not list(trainer.model.named_buffers()), 'Unexpected groups, parameters or buffers')
    for name, saved in frozen.saved.items():
        require(type(saved['state'].get('step')) is int and saved['gradient'] is None, 'Expected native integer/None recovery state')
        require(saved['parameter'].dtype == torch.float32 and bool(torch.isfinite(saved['parameter']).all().item()), 'Invalid parameter')
        for key in ('exp_avg', 'exp_avg_sq'):
            value = saved['state'][key]
            require(value.shape == saved['parameter'].shape and value.dtype == torch.float32 and
                    bool(torch.isfinite(value).all().item()), f'Invalid Adam {key}: {name}')
        require(bool((saved['state']['exp_avg_sq'] >= 0).all().item()), 'Negative second moment')
    require(trainer.model.gaussians.thermal_dc.shape[1:] == (1, 3), 'Expected static thermal head')
    require(trainer.thermal_targets.shape == (644, 3, 240, 320) and trainer.thermal_targets.dtype == torch.uint8,
            'Unexpected snapshot thermal cache')
    guard = OtherState(trainer, views, frozen)
    ownership['guard'] = guard  # Caller finally can restore even if later input/ROI checks fail.
    guard.verify()
    decoded = {}
    def pixels(path):
        require(path in metadata['image_sha256'], f'Decode outside allowed training paths: {path}')
        if path not in decoded:
            require(base.sha256(path) == metadata['image_sha256'][path], 'Input bytes changed before decode')
            with Image.open(path) as image:
                require(image.size == (320, 240), 'Input image resolution changed')
                decoded[path] = torch.from_numpy(np.array(image.convert('RGB'), dtype=np.uint8)).permute(2, 0, 1)
        return decoded[path]
    for index, view in views.items():
        require(view.frame_idx == index and view.alpha is None, 'View row/alpha mismatch')
        require(torch.equal(view.rgb.cpu(), pixels(metadata['rgb_paths'][str(index)]).float() / 255.), 'RGB cache mismatch')
    ir_targets = {}
    for source, row in metadata['first_ir_targets'].items():
        ir_targets[int(source)] = {'C': pixels(row['correct_path']), 'W': pixels(row['wrong_path'])}
        historical = ir_targets[int(source)]['C' if state_id[0] == 'C' else 'W']
        require(torch.equal(trainer.thermal_targets[int(source)].cpu(), historical), 'Historical cache target identity differs')
    region_masks, gradient_error = base.fixed_region_functions()
    observer_targets = {}
    for index in OBSERVERS:
        gt = views[index].rgb.detach().cpu().permute(1, 2, 0).numpy()
        thermal = pixels(metadata['observer_correct_ir_paths'][str(index)]).permute(1, 2, 0).numpy().astype(np.float32) / 255.
        mask = region_masks(gt, thermal)['dark_thermal_structure']
        samples = gradient_error(gt, gt, mask)['gradient_samples']
        require(samples > 0, 'Empty observer ROI')
        observer_targets[index] = {'gt': gt, 'mask': mask, 'samples': samples}
    require(set(decoded) == set(metadata['image_sha256']), 'Decoded path set differs from fixed input roles')
    guard.bind_immutable_inputs({'decoded_pixels': decoded, 'ir_targets': ir_targets, 'observer_targets': observer_targets})
    guard.verify()
    return trainer, views, frozen, guard, ir_targets, observer_targets, gradient_error, {
        'step_load_normalization': step_conversions, 'decoded_image_sha256': metadata['image_sha256'],
        'decoded_pixel_fingerprint': {path: base.fingerprint(value) for path, value in decoded.items()},
        'observer_roi_fingerprint': {str(index): base.fingerprint(value['mask']) for index, value in observer_targets.items()},
        'immutable_input_sha256': guard.immutable_input_hash,
        'thermal_cache_sha256': base.tree_hash(trainer.thermal_targets),
        'historical_launch_source_sha256': trainer.research_launch['source_hashes'],
        'state_fields': [label for _, _, label, _ in guard.bindings]}


def gradients(trainer, views, frozen, guard, indices, *, ir_kind=None, ir_targets=None):
    guard.restore()
    frozen.optimizer.zero_grad(set_to_none=True)
    loss_value = 0.
    for index in (indices if ir_kind is None else indices[:1]):
        view = views[index]
        prediction, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color,
                                                                thermal=ir_kind is not None)
        require(bool(torch.isfinite(prediction).all().item()), 'Nonfinite gradient forward')
        loss = (base.native_loss(prediction, view.rgb) / 4 if ir_kind is None else
                .1 * (prediction - ir_targets[index][ir_kind].to(prediction).div(255.)).abs().mean())
        require(bool(torch.isfinite(loss).item()), 'Nonfinite loss')
        loss_value += loss.detach().item()
        loss.backward()
    answer = {name: base.cpu_clone(p.grad) for name, p in frozen.parameters.items()}
    stats = {name: tensor_stats(g) for name, g in answer.items()}
    require(answer['thermal_dc'] is None if ir_kind is None else
            answer['sh_coefficients_0'] is None and answer['sh_coefficients_rest'] is None, 'Private gradient scope changed')
    guard.verify_gradient_only_changed()
    guard.restore()
    return answer, {'loss_at_theta0': loss_value, 'groups': stats, 'rng_sha256': guard.rng_hash}


def native_endpoint(frozen, guard, rgb, ir=None):
    guard.restore()
    combined = {}
    for name, p in frozen.parameters.items():
        a, b = rgb[name], None if ir is None else ir[name]
        a = None if a is None else a.to(p.device)
        b = None if b is None else b.to(p.device)
        combined[name] = b if a is None else a if b is None else a + b
    positions, steps = frozen.step(combined)
    guard.aliases()
    captured = frozen.capture()
    if ir is None:
        require(base.tree_hash(captured['thermal_dc']) == base.tree_hash(frozen.saved['thermal_dc']),
                'RGB-only None changed thermal parameter/gradient/moments/step/group')
    fingerprint = base.tree_hash(captured)
    positions = {name: base.cpu_clone(value) for name, value in positions.items()}
    record = {'state_component_sha256': fingerprint, 'steps_after': steps,
              'per_group_state_fingerprint': {name: base.fingerprint(row) for name, row in captured.items()},
              'steps_before': {name: saved['state']['step'] for name, saved in frozen.saved.items()},
              'actual_delta_from_theta0': {name: delta_stats(positions[name], frozen.saved[name]['parameter']) for name in frozen.names}}
    guard.restore()
    return positions, record


def native_binaries():
    from Optim.Losses.DSSIM import fused_dssim  # Import fixed installed SSIM; no forward.
    found = {str(Path(module.__file__).resolve()): base.sha256(module.__file__)
            for name, module in sys.modules.copy().items() if getattr(module, '__file__', None)
            and Path(module.__file__).suffix.lower() in ('.pyd', '.so', '.dll')
            and ('FasterGS4D' in name or 'ssim' in name.lower())}
    require(found == EXPECTED_BINARIES, 'Loaded native module paths/hashes differ from frozen installed kernels')
    return found


def check_engineering_receipts(paths, metadata_path, metadata):
    require(paths is not None and len(paths) == 4, 'Four engineering receipts required before any response')
    receipts = {}
    for path in paths:
        r = read_json(path)
        require(r['schema'] == 'ir_target_response.engineering.v1' and r['kind'] == 'engineering' and r['complete'],
                'Engineering receipt incomplete/wrong kind')
        state_id = r['state_id']
        require(state_id in STATE_IDS and state_id not in receipts, 'Duplicate/unknown engineering state')
        require(r['metadata_sha256'] == base.sha256(metadata_path) and r['protocol_sha256'] == metadata['protocol_sha256'] and
                r['snapshot_sha256'] == metadata['states'][state_id]['sha256'], 'Engineering binding differs')
        require(r['engineering']['same_g_native_replay_bitwise'] and r['engineering']['integer_steps'] and
                r['engineering']['thermal_none_skipped'] and r['engineering']['parameter_aliases'], 'Engineering failed')
        require(r['final_checks'] == {'restored_exactly': True, 'inputs_unchanged': True, 'model_saved': False},
                'Engineering final checks failed')
        check_files(r['native_binary_sha256'])
        receipts[state_id] = {'path': str(Path(path).resolve()), 'sha256': base.sha256(path), 'receipt': r}
    require(set(receipts) == set(STATE_IDS), 'Engineering matrix incomplete')
    binaries = [row['receipt']['native_binary_sha256'] for row in receipts.values()]
    require(all(value == binaries[0] for value in binaries), 'Engineering native kernels differ')
    return receipts


def gpu_attempt(args, metadata, out):
    receipts = check_engineering_receipts(args.engineering_receipts, args.metadata, metadata) if args.run else None
    base.runtime()
    global torch, np
    torch, np = base.torch, base.np
    require(torch.cuda.is_available(), 'Native engineering/response requires CUDA')
    kind = 'response' if args.run else 'engineering'
    result = {'schema': f'ir_target_response.{kind}.v1', 'kind': kind, 'state_id': args.state,
              'complete': False, 'metadata_sha256': base.sha256(args.metadata),
              'protocol_sha256': metadata['protocol_sha256'], 'snapshot_sha256': metadata['states'][args.state]['sha256'],
              'scope': 'Saved-LR conditional response; not a continuation iteration, validation or algorithm gate',
              'runtime': {'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                          'gpu': torch.cuda.get_device_name()}, 'conditions': []}
    guard, error, partial_id, ownership = None, None, 0, {}
    def partial():
        nonlocal partial_id
        write_new(out / f'partial_{partial_id:03d}.json', result)
        partial_id += 1
    started = time.monotonic()
    try:
        trainer, views, frozen, guard, ir_targets, targets, gradient_error, details = load_state(metadata, args.state, ownership)
        result.update(details)
        result.update(frozen_parameter_optimizer_sha256=frozen.signature, frozen_rng_sha256=guard.rng_hash,
                      other_state_sha256=guard.signature, view_settings_sha256=guard.camera_signature)
        result['native_binary_sha256'] = native_binaries()
        require(result['native_binary_sha256'], 'Native binaries not recorded')
        if not args.run:
            gr, gradient_record = gradients(trainer, views, frozen, guard, BATCHES[0])
            first, first_record = native_endpoint(frozen, guard, gr)
            second, second_record = native_endpoint(frozen, guard, gr)
            require(first_record == second_record and all(torch.equal(first[n].view(torch.int32), second[n].view(torch.int32))
                    for n in frozen.names), 'Same-g native replay differs bitwise')
            require(first_record['steps_after']['thermal_dc'] == frozen.saved['thermal_dc']['state']['step'] and
                    torch.equal(first['thermal_dc'].view(torch.int32), frozen.saved['thermal_dc']['parameter'].view(torch.int32)),
                    'RGB None thermal state was updated')
            result['engineering'] = {'same_g_native_replay_bitwise': True, 'integer_steps': True,
                                     'thermal_none_skipped': True, 'parameter_aliases': True,
                                     'rgb_source_indices': BATCHES[0], 'gradient_record': gradient_record,
                                     'native_replay': first_record, 'observer_forwards': 0,
                                     'correct_wrong_gradients_generated': False}
        else:
            expected = receipts[args.state]['receipt']
            for key in ('frozen_parameter_optimizer_sha256', 'frozen_rng_sha256', 'other_state_sha256',
                        'view_settings_sha256', 'native_binary_sha256', 'immutable_input_sha256'):
                require(result[key] == expected[key], f'Response load differs from engineering: {key}')
            result['engineering_bindings'] = {s: {'path': row['path'], 'sha256': row['sha256']} for s, row in receipts.items()}
            def measure(label, positions, repeats):
                records = []
                with torch.no_grad():
                    for repetition in range(repeats):
                        guard.restore()
                        frozen.apply_positions(positions)
                        endpoint_hash = base.tree_hash(frozen.capture())
                        frames = {}
                        for index in OBSERVERS:
                            view = views[index]
                            prediction, _ = trainer.renderer.render_image_training(view, False, view.camera.background_color)
                            require(bool(torch.isfinite(prediction).all().item()), 'Nonfinite observer forward')
                            image = prediction.detach().cpu().permute(1, 2, 0).numpy()
                            frame = {'native_rgb_loss': base.native_loss(prediction, view.rgb).item(),
                                     **gradient_error(image, targets[index]['gt'], targets[index]['mask'])}
                            require(frame['gradient_samples'] == targets[index]['samples'] and
                                    all(math.isfinite(frame[key]) for key in ('native_rgb_loss', 'gradient_MAE', 'gradient_abs_error_sum')),
                                    'Observer sufficient statistics invalid')
                            frames[str(index)] = frame
                        guard.verify(optimizer=False)
                        require(base.tree_hash(frozen.capture()) == endpoint_hash, 'Observer changed endpoint parameters/Adam')
                        records.append({'repeat': repetition, 'frames': frames, 'aggregate': aggregate(frames),
                                        'optimizer_state_for_forward': 'restored_S; only endpoint parameters loaded'})
                        guard.restore()
                guard.restore()
                return {'label': label, 'records': records}
            theta0 = {name: row['parameter'] for name, row in frozen.saved.items()}
            result['theta0_calibration'] = measure('theta0', theta0, 16)
            partial()
            for batch, indices in enumerate(BATCHES):
                condition = {'batch': batch, 'rgb_indices': indices, 'thermal_source_row': indices[0],
                             'wrong_target_train_row': metadata['first_ir_targets'][str(indices[0])]['wrong_target_train_row'],
                             'gradient_generations': []}
                result['conditions'].append(condition)
                previous = None
                for generation in range(2):
                    print(f'{args.state} batch {batch + 1}/8 gradient {generation + 1}/2', flush=True)
                    gradients_by_kind, diagnostics = {}, {}
                    gradients_by_kind['R'], diagnostics['R'] = gradients(trainer, views, frozen, guard, indices)
                    order = ['C', 'W'] if generation == 0 else ['W', 'C']
                    for key in order:
                        gradients_by_kind[key], diagnostics[key] = gradients(trainer, views, frozen, guard, indices,
                                                                              ir_kind=key, ir_targets=ir_targets)
                    row = {'generation': generation, 'states': {}, 'updates': {}, 'gradient_diagnostics': diagnostics,
                           'gradient_order': ['R', *order], 'observer_order': ['R_pre', order[0], 'R_mid', order[1], 'R_post']}
                    condition['gradient_generations'].append(row)
                    if previous is not None:
                        row['gradient_repeat_difference'] = {key: {name:
                            ({'both_unused': True} if gradients_by_kind[key][name] is None and previous[key][name] is None else
                             tensor_stats(gradients_by_kind[key][name].double() - previous[key][name].double()))
                            for name in frozen.names} for key in ('R', 'C', 'W')}
                    positions = {}
                    for key in ['R', *order]:
                        positions[key], row['updates'][key] = native_endpoint(frozen, guard, gradients_by_kind['R'],
                                                                            None if key == 'R' else gradients_by_kind[key])
                    for name in ('sh_coefficients_0', 'sh_coefficients_rest'):
                        require(all(torch.equal(positions['R'][name].view(torch.int32), positions[key][name].view(torch.int32))
                                    for key in ('C', 'W')), 'IR target changed private RGB SH update')
                    row['rgb_private_updates_bitwise_equal'] = True
                    row['endpoint_parameter_differences'] = {label: {name: delta_stats(positions[a][name], positions[b][name])
                        for name in frozen.names} for label, a, b in [('correct_minus_rgb', 'C', 'R'),
                                                                    ('wrong_minus_rgb', 'W', 'R'), ('correct_minus_wrong', 'C', 'W')]}
                    for label in row['observer_order']:
                        row['states'][label] = measure(label, positions['R' if label.startswith('R_') else label], 4)
                    row['comparisons'] = compare_states(row['states'], result['theta0_calibration'])
                    guard.restore()
                    row['restoration_exact'] = True
                    partial()
                    previous = gradients_by_kind if generation == 0 else None
                    del positions, gradients_by_kind
            require(len(result['conditions']) == 8 and all(len(c['gradient_generations']) == 2 for c in result['conditions']),
                    'Incomplete S response matrix')
        guard.restore()
        result['complete'] = True
    except BaseException as caught:
        error = caught
        result['complete'] = False
        result['error'] = {'type': type(caught).__name__, 'message': str(caught), 'traceback': traceback.format_exc()}
    finally:
        try:
            guard = guard or ownership.get('guard')
            require(guard is not None, 'Full S was not captured; recovery validation incomplete')
            guard.restore()
            require(base.sha256(args.metadata) == result['metadata_sha256'], 'Metadata file changed during attempt')
            validate_metadata(args.metadata)
            check_files(result.get('native_binary_sha256', {}))
            if receipts:
                check_files({row['path']: row['sha256'] for row in receipts.values()})
            result['final_checks'] = {'restored_exactly': True, 'inputs_unchanged': True, 'model_saved': False}
        except BaseException as failure:
            result['complete'] = False
            result['final_check_error'] = {'type': type(failure).__name__, 'message': str(failure), 'traceback': traceback.format_exc()}
            error = error or failure
        result['elapsed_seconds'] = time.monotonic() - started
        write_new(out / 'result.json', result)
    if error:
        raise RuntimeError(f'{kind} failed; preserved {out / "result.json"}') from error
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--inspect', action='store_true')
    modes.add_argument('--cpu-check', action='store_true')
    modes.add_argument('--engineering', action='store_true')
    modes.add_argument('--run', action='store_true')
    parser.add_argument('--gpu', action='store_true', help='Explicit native GPU operation; never implied by metadata preparation')
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--state', choices=STATE_IDS)
    parser.add_argument('--engineering-receipts', nargs=4, type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(not args.gpu or args.engineering or args.run, '--gpu is only valid for engineering or response')
    require(not args.run or args.gpu, '--run additionally requires explicit --gpu')
    out = new_output(args.out)
    try:
        if args.cpu_check:
            write_new(out / 'cpu_checks.json', cpu_checks())
        elif args.inspect:
            write_new(out / 'metadata.json', inspect_inputs())
        else:
            require(args.metadata is not None, '--metadata required')
            metadata = validate_metadata(args.metadata)
            if args.engineering and not args.gpu:
                write_new(out / 'engineering_cpu.json', {'kind': 'cpu_preparation', 'complete': True,
                          'metadata_sha256': base.sha256(args.metadata), 'cpu_checks': cpu_checks(),
                          'actual_recovery_validated': False, 'native_replay_passed': False,
                          'response_eligible': False, 'images_decoded': False})
            else:
                require(args.state is not None, 'One fixed --state required for a full S attempt')
                gpu_attempt(args, metadata, out)
    except BaseException as caught:
        write_new(out / 'failure.json', {'type': type(caught).__name__, 'message': str(caught),
                                       'traceback': traceback.format_exc(), 'attempt_directory': str(out)})
        raise
    print(str(out), flush=True)


if __name__ == '__main__':
    main()
