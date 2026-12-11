"""Protocol10 conditional spatial size readout and JSON-only training audit.

No rendering, optimizer, gradient, sampling or split implementation lives here.
Default raw/unaudited training never imports this module. All tensor temporaries
are local; the only persistent Trainer object is a plain JSON audit dictionary.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from pathlib import Path
import time
import weakref

import torch

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / 'reports/PROTOCOL_10_CONDITIONAL_SHAPE_TRAINING.md'
SCHEMA = 'shape_topology.audit.v1'
BLOCK_SIZE = 32768
MODES = ('raw', 'conditional')
GEOMETRY = {'_spatial_means': 3, '_temporal_means': 1, '_opacities': 1,
            '_spatial_scales': 3, '_temporal_scales': 1,
            '_left_isoclinic_rotations': 4, '_right_isoclinic_rotations': 4}
_VERIFIED = weakref.WeakKeyDictionary()
_ROTATION = None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _rotation_function():
    global _ROTATION
    if _ROTATION is None:
        source = Path(__file__).with_name('utils.py')
        names = ('quaternion_to_left_isoclinic', 'quaternion_to_right_isoclinic', 'build_4d_rotation')
        nodes = [node for node in ast.parse(source.read_text(encoding='utf-8')).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
        require(len(nodes) == 3 and {node.name for node in nodes} == set(names), 'Missing native rotation definitions')
        require(all(not node.decorator_list for node in nodes), 'Unexpected rotation decorators')
        namespace = {'torch': torch}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
        _ROTATION = namespace['build_4d_rotation']
    return _ROTATION


@torch.no_grad()
def conditional_radii(gaussians):
    """Return (float64 radii, native-float32 degenerate mask, JSON metadata).

    Radii of the existing native-degenerate rotation rows are NaN sentinels,
    never used for comparison. Every other invalid row stops explicitly.
    Both CPU and CUDA follow this function; no device transfer/RNG is performed.
    """
    spatial = gaussians._spatial_scales
    n, device = spatial.shape[0], spatial.device
    tensors = {name: getattr(gaussians, name) for name in GEOMETRY}
    for name, value in tensors.items():
        require(value.dtype == torch.float32 and value.device == device and
                tuple(value.shape) == (n, GEOMETRY[name]), f'Invalid geometry tensor contract: {name}')
    radii = torch.full((n,), float('nan'), dtype=torch.float64, device=device)
    degenerate = torch.empty(n, dtype=torch.bool, device=device)
    build_rotation = _rotation_function()
    for start in range(0, n, BLOCK_SIZE):
        end = min(n, start + BLOCK_SIZE)
        left32 = tensors['_left_isoclinic_rotations'][start:end]
        right32 = tensors['_right_isoclinic_rotations'][start:end]
        # Exactly the original pruning expression and float32 boundary.
        bad_rotation = (left32.mul(left32).sum(dim=1) < 1e-8) | (right32.mul(right32).sum(dim=1) < 1e-8)
        degenerate[start:end] = bad_rotation
        usable = ~bad_rotation
        if not bool(usable.any()):
            continue
        values = {name: value[start:end][usable].detach().double() for name, value in tensors.items()}
        require(all(bool(torch.isfinite(value).all()) for value in values.values()),
                f'Nonfinite nondegenerate geometry in block {start}:{end}')
        R = build_rotation(values['_left_isoclinic_rotations'], values['_right_isoclinic_rotations'])
        logs = torch.cat((values['_spatial_scales'], values['_temporal_scales']), dim=1)
        sigma = (R * (2 * logs).exp()[:, None, :]) @ R.transpose(1, 2)
        require(bool(torch.isfinite(sigma).all()), f'Nonfinite covariance in block {start}:{end}')
        b, c = sigma[:, 3, 3], sigma[:, :3, 3]
        require(bool((b > 0).all()), f'Nonpositive temporal variance in block {start}:{end}')
        Q = sigma[:, :3, :3] - c[:, :, None] * c[:, None, :] / b[:, None, None]
        require(bool(torch.isfinite(Q).all()), f'Nonfinite conditional covariance in block {start}:{end}')
        eigenvalues = torch.linalg.eigvalsh(Q)
        require(bool(torch.isfinite(eigenvalues).all()) and bool((eigenvalues[:, 0] > 0).all()),
                f'Nonpositive/nonfinite conditional covariance eigenvalue in block {start}:{end}')
        radii[start:end][usable] = eigenvalues[:, -1].sqrt()
    return radii, degenerate, {'readout': 'conditional', 'dtype': 'float64', 'block_size': BLOCK_SIZE,
        'point_count': n, 'native_degenerate_rotation_count': int(degenerate.sum().item()),
        'invalid_nondegenerate_policy': 'raise; no clipping/fallback',
        'degenerate_policy': 'original float32 raw-log comparison, followed by original prune'}


@torch.no_grad()
def conditional_size_mask(gaussians, threshold: float, *, small: bool):
    require(math.isfinite(threshold) and threshold > 0, 'Invalid spatial size threshold')
    radii, degenerate, info = conditional_radii(gaussians)
    mask = radii <= threshold if small else radii > threshold
    if bool(degenerate.any()):
        raw = gaussians._spatial_scales[degenerate].max(dim=1).values
        mask[degenerate] = raw <= math.log(threshold) if small else raw > math.log(threshold)
    info.update(threshold=float(threshold), comparison='<=' if small else '>')
    return mask, info


def validate_configuration(trainer, dataset=None):
    mode = getattr(trainer, 'DENSIFICATION_SHAPE_MODE', 'raw')
    enabled = getattr(trainer, 'DENSIFICATION_SHAPE_AUDIT', False)
    require(mode in MODES and type(enabled) is bool, 'Invalid shape mode/audit flag')
    if not enabled:
        require(mode == 'raw' and getattr(trainer, 'shape_topology_audit', None) is None,
                'Conditional or restored audited training cannot disable shape audit')
        return False
    require(getattr(trainer, 'MOMENT_MODE', 'native') == 'native' and
            getattr(trainer, 'moment_training_audit', None) is None, 'Shape experiment requires native Adam history')
    require(trainer.BATCH_SIZE == 4 and trainer.THERMAL_WEIGHT in (0., .1), 'Shape experiment requires batch4 and IR 0/.1')
    require(getattr(trainer, 'THERMAL_BATCH_MODE', 'first') == 'first' and not trainer.THERMAL_PROJECT and
            not trainer.THERMAL_DYNAMIC and trainer.GUIDANCE_MODE == 'none', 'Shape experiment forbids auxiliary mechanisms')
    require(trainer.LOSS.LAMBDA_L1 == .8 and trainer.LOSS.LAMBDA_DSSIM == .2, 'RGB loss differs from protocol')
    require(trainer.DENSIFICATION_PERCENT_DENSE == .01 and trainer.DENSIFICATION_GRAD_THRESHOLD == .0002 and
            trainer.MAX_GAUSSIANS == 1500000, 'Density thresholds/cap differ from protocol')
    require(not trainer.RUN_VALIDATION and not trainer.WANDB.ACTIVATE and not trainer.GUI.ACTIVATE,
            'Shape experiment forbids validation/display callbacks')
    if dataset is not None:
        allowed = {(ROOT/'data'/name).resolve() for name in ('validation', 'validation_wrongtime')}
        require(Path(dataset.dataset_path).resolve() in allowed, 'Unexpected shape training dataset')
    return True


def runtime_identity():
    import Framework
    config = Path(Framework.config.path).resolve()
    manifest = (Path(Framework.config.DATASET.PATH)/'alignment.json').resolve()
    sources = [Path(__file__).resolve(), Path(__file__).with_name('Model.py').resolve(),
               Path(__file__).with_name('Trainer.py').resolve(), Path(__file__).with_name('utils.py').resolve()]
    return {'config_path': str(config), 'config_sha256': file_sha(config),
            'manifest_path': str(manifest), 'manifest_sha256': file_sha(manifest),
            'protocol_path': str(PROTOCOL), 'protocol_sha256': file_sha(PROTOCOL),
            'implementation_sha256': {str(path): file_sha(path) for path in sources}}


def write_audit(trainer):
    path = Path(trainer.output_directory)/'shape_topology_audit.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(trainer.shape_topology_audit, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temporary, path)


def _validate_counts(trainer, audit, completed, *, check_coefficient=True):
    ir_per_step = int(trainer.THERMAL_WEIGHT > 0)
    require(audit['completed_steps'] == completed and audit['last_completed_iteration'] == (completed-1 if completed else None),
            'Shape completed iteration count mismatch')
    require(audit['rgb_view_observations'] == 4*completed and audit['ir_view_observations'] == ir_per_step*completed,
            'Shape observation count mismatch')
    require(audit['phase_counts'] == {'rgb': 4*completed, 'ir': ir_per_step*completed}, 'Shape phase count mismatch')
    require(len(audit['first_eight_steps']) == min(completed, 8), 'Shape first-eight history mismatch')
    require(audit['max_step_coefficient_error'] == 0. and len(audit['sequence_digest']) == 64,
            'Shape coefficient or sequence digest mismatch')
    if check_coefficient:
        # Reproduce the actual one-term-per-step Python float accumulation,
        # without a tolerance and without assuming sum()'s Python-version algorithm.
        expected_coefficient = 0.
        for _ in range(completed):
            expected_coefficient += float(trainer.THERMAL_WEIGHT)
        require(math.isfinite(audit['thermal_loss_coefficient_sum']) and
                audit['thermal_loss_coefficient_sum'] == expected_coefficient,
                'Shape cumulative IR coefficient differs from exact scalar replay')


def _expected_density_iterations(trainer, completed):
    return list(range(trainer.DENSIFICATION_START_ITERATION,
                      min(trainer.DENSIFICATION_END_ITERATION, completed-1)+1,
                      trainer.DENSIFICATION_INTERVAL))


def initialize(trainer, dataset=None):
    require(validate_configuration(trainer, dataset), 'Shape audit is not enabled')
    mode = trainer.DENSIFICATION_SHAPE_MODE
    audit = getattr(trainer, 'shape_topology_audit', None)
    if trainer in _VERIFIED:
        require(_VERIFIED[trainer] == mode and audit['mode'] == mode and audit['enabled'] is True,
                'Shape mode changed in running Trainer')
        return audit
    identity = json.loads(json.dumps(runtime_identity(), allow_nan=False))
    if audit is None:
        require(trainer.model.num_iterations_trained == 0, 'Cannot enter audited shape mode without full audit history')
        audit = {'schema': SCHEMA, 'mode': mode, 'enabled': True, 'complete': False,
                 'completed_steps': 0, 'last_completed_iteration': None, 'batch_size': 4,
                 'thermal_weight': float(trainer.THERMAL_WEIGHT), 'thermal_batch_mode': 'first',
                 'rgb_view_observations': 0, 'ir_view_observations': 0, 'phase_counts': {'rgb': 0, 'ir': 0},
                 'thermal_loss_coefficient_sum': 0., 'max_step_coefficient_error': 0.,
                 'first_eight_steps': [], 'last_step': None,
                 'sequence_digest': hashlib.sha256(b'').hexdigest(),
                 'sequence_digest_algorithm': 'sha256(bytes.fromhex(previous_digest) + canonical_UTF8_JSON_step)',
                 'density_events': [], 'failures': [], 'identity': identity, 'runtime_verifications': []}
        trainer.shape_topology_audit = audit
    else:
        require(audit['schema'] == SCHEMA and audit['mode'] == mode and audit['enabled'] is True and
                audit['identity'] == identity and audit['thermal_weight'] == trainer.THERMAL_WEIGHT,
                'Restored shape mode/source/config/data differs')
        require(not audit['complete'] and not audit['failures'], 'Cannot resume completed or failed shape history')
        _validate_counts(trainer, audit, trainer.model.num_iterations_trained)
        iterations = [event['iteration'] for event in audit['density_events']]
        require(iterations == _expected_density_iterations(trainer, audit['completed_steps']) and
                all(event['complete'] for event in audit['density_events']),
                'Restored density event sequence is invalid')
    audit['runtime_verifications'].append({'pid': os.getpid(), 'completed_steps': audit['completed_steps']})
    _VERIFIED[trainer] = mode
    write_audit(trainer)
    return audit


def record_failure(trainer, stage, iteration, error, extra=None):
    audit = getattr(trainer, 'shape_topology_audit', None)
    if audit is not None:
        audit['complete'] = False
        audit['failures'].append({'stage': stage, 'iteration': int(iteration), 'type': type(error).__name__,
                                  'message': str(error)[:2000], 'details': extra})
        write_audit(trainer)


class TrainingStep:
    def __init__(self, trainer, iteration):
        self.trainer, self.iteration = trainer, int(iteration)
        self.phases = []

    def __enter__(self):
        try:
            self.audit = initialize(self.trainer)
            require(not self.audit['complete'] and not self.audit['failures'], 'Shape history is completed/failed')
            require(self.iteration == self.audit['completed_steps'] == self.trainer.model.num_iterations_trained,
                    'Shape iteration is not the next complete step')
            return self
        except BaseException as error:
            record_failure(self.trainer, 'step_begin', self.iteration, error)
            raise

    def record(self, task, frame_index, coefficient):
        self.phases.append({'task': task, 'frame_index': int(frame_index), 'coefficient': float(coefficient)})

    def __exit__(self, kind, error, tb):
        if error is not None:
            record_failure(self.trainer, 'training_iteration', self.iteration, error,
                           {'phases_completed': self.phases, 'completed_update_recorded': False})
            return False
        try:
            use_ir = self.trainer.THERMAL_WEIGHT > 0
            expected = ['rgb', 'ir', 'rgb', 'rgb', 'rgb'] if use_ir else ['rgb']*4
            require([p['task'] for p in self.phases] == expected, 'Shape RGB/IR backward schedule changed')
            require(all(p['coefficient'] == (.25 if p['task']=='rgb' else .1) for p in self.phases),
                    'Shape loss coefficient differs')
            rgb = [p['frame_index'] for p in self.phases if p['task']=='rgb']
            ir = [p['frame_index'] for p in self.phases if p['task']=='ir']
            coeff = [p['coefficient'] for p in self.phases if p['task']=='ir']
            require(ir == ([rgb[0]] if use_ir else []), 'IR render is not from first RGB slot')
            item = {'iteration': self.iteration, 'rgb_frame_indices': rgb,
                    'thermal_frame_indices': ir, 'ir_loss_coefficients': coeff, 'phases': self.phases}
            blob = json.dumps(item, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
            audit = self.audit
            audit['sequence_digest'] = hashlib.sha256(bytes.fromhex(audit['sequence_digest'])+blob).hexdigest()
            audit['completed_steps'] += 1; audit['last_completed_iteration'] = self.iteration
            audit['rgb_view_observations'] += len(rgb); audit['ir_view_observations'] += len(ir)
            audit['phase_counts']['rgb'] += len(rgb); audit['phase_counts']['ir'] += len(ir)
            error_coefficient = abs(sum(coeff)-self.trainer.THERMAL_WEIGHT)
            audit['thermal_loss_coefficient_sum'] += sum(coeff)
            audit['max_step_coefficient_error'] = max(audit['max_step_coefficient_error'], error_coefficient)
            require(error_coefficient == 0., 'First-IR coefficient changed')
            if len(audit['first_eight_steps']) < 8: audit['first_eight_steps'].append(item)
            audit['last_step'] = item
        except BaseException as failure:
            record_failure(self.trainer, 'step_audit', self.iteration, failure)
            raise
        return False


def training_step(trainer, iteration):
    return TrainingStep(trainer, iteration)


def _synchronize(gaussians):
    if gaussians._spatial_means.device.type == 'cuda':
        torch.cuda.synchronize(gaussians._spatial_means.device)


class DensityEvent:
    def __init__(self, trainer, iteration):
        self.trainer, self.iteration = trainer, int(iteration)
        self.event = None

    def __enter__(self):
        try:
            audit = initialize(self.trainer)
            require(not audit['complete'] and not audit['failures'], 'Shape history is completed/failed')
            require(self.iteration == audit['completed_steps'] == self.trainer.model.num_iterations_trained,
                    'Density callback iteration mismatch')
            require(not audit['density_events'] or audit['density_events'][-1]['iteration'] < self.iteration,
                    'Density event repeated/out of order')
            g = self.trainer.model.gaussians
            require(g.percent_dense == self.trainer.DENSIFICATION_PERCENT_DENSE and
                    math.isfinite(g.training_cameras_extent) and g.training_cameras_extent > 0,
                    'Stored Gaussian extent/percent_dense is invalid')
            _synchronize(g); self.started = time.perf_counter()
            n = len(g._spatial_means)
            cap = self.trainer.MAX_GAUSSIANS
            scores = g.densification_info[1] / g.densification_info[0].clamp_min(1.)
            candidates = int((scores >= self.trainer.DENSIFICATION_GRAD_THRESHOLD).sum().item())
            self.event = {'iteration': self.iteration, 'mode': self.trainer.DENSIFICATION_SHAPE_MODE,
                'size_readout_identity': 'raw_float32_log' if self.trainer.DENSIFICATION_SHAPE_MODE=='raw' else 'conditional_float64_Q',
                'N_before': n, 'cap': cap, 'available_before': cap-n,
                'original_density_threshold': float(self.trainer.DENSIFICATION_GRAD_THRESHOLD),
                'original_score_candidate_count': candidates, 'cap_limited': candidates > max(0,cap-n),
                'cap_full_before': n >= cap, 'oversize_prune_enabled': self.iteration > self.trainer.OPACITY_RESET_INTERVAL,
                'timing_definition': 'synchronized host wall seconds; includes audit and size readout', 'complete': False}
            return self.event
        except BaseException as error:
            record_failure(self.trainer, 'density_begin', self.iteration, error, self.event)
            raise

    def __exit__(self, kind, error, tb):
        if error is not None:
            record_failure(self.trainer, 'density_callback', self.iteration, error, self.event)
            return False
        try:
            _synchronize(self.trainer.model.gaussians)
            self.event['seconds'] = time.perf_counter()-self.started
            self.event['N_after'] = len(self.trainer.model.gaussians._spatial_means)
            require(self.event['N_after'] == self.event['N_after_append']-self.event['prune_counts']['union'],
                    'Density size accounting differs')
            require(self.event['N_after'] <= self.event['cap'], 'Density exceeded cap')
            self.event['capacity_fraction_after'] = self.event['N_after']/self.event['cap']
            self.event['complete'] = True
            self.trainer.shape_topology_audit['density_events'].append(self.event)
        except BaseException as failure:
            record_failure(self.trainer, 'density_audit', self.iteration, failure, self.event)
            raise
        return False


def density_event(trainer, iteration):
    return DensityEvent(trainer, iteration)


def before_recovery(trainer):
    audit = initialize(trainer)
    require(not audit['complete'] and not audit['failures'], 'Cannot save failed/completed shape recovery')
    checkpoint_boundary = audit['completed_steps'] % 5000 == 0 or audit['completed_steps'] == trainer.NUM_ITERATIONS
    _validate_counts(trainer, audit, trainer.model.num_iterations_trained, check_coefficient=checkpoint_boundary)
    if checkpoint_boundary:
        write_audit(trainer)


def finalize(trainer):
    try:
        audit = initialize(trainer)
        require(not audit['complete'] and not audit['failures'], 'Cannot finalize failed/completed shape history')
        _validate_counts(trainer, audit, trainer.model.num_iterations_trained)
        require(audit['completed_steps'] == trainer.NUM_ITERATIONS, 'Shape training did not reach configured endpoint')
        expected = _expected_density_iterations(trainer, trainer.NUM_ITERATIONS)
        require([event['iteration'] for event in audit['density_events']] == expected and
                all(event['complete'] for event in audit['density_events']), 'Missing density callbacks')
        audit['complete'] = True
        write_audit(trainer)
    except BaseException as error:
        record_failure(trainer, 'finalize', trainer.model.num_iterations_trained, error)
        raise
