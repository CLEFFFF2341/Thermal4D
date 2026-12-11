"""Protocol12 integration draft; NOT installed in the live src tree.

Intended destination: src/Methods/FasterGS4D/CapacityTraining.py. Requires the
separately prepared CapacityOps/CapacitySampling modules and explicit Trainer/
Model hooks. Only syntax is checked before the live Phase11 queue completes.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch

from Methods.FasterGS4D import CapacityOps as ops
from Methods.FasterGS4D.CapacitySampling import FixedSequenceSampler, sequence_digest
from Methods.FasterGS4D.StructureGuidance import support

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / 'reports/PROTOCOL_12_CAPACITY_TRAINING.md'
COUNT_PLAN = ROOT / 'reports/capacity_budget_cpu_attempt1/schedule.json'
SEQUENCE_ROOT = ROOT / 'reports/capacity_sampling_cpu_attempt1'
WRONG_MAPPING = ROOT / 'reports/phase05_wrongtime_mapping.json'
MODES = ('screen', 'error', 'dark', 'rgb', 'wrong', 'ir')
SCHEMA = 'capacity_training.audit.v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha(tensor):
    value = tensor.detach().contiguous().cpu()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def validate_configuration(trainer, dataset=None):
    t = trainer
    require(t.CAPACITY_MODE in MODES, 'Unknown capacity mode')
    require(getattr(t, 'MOMENT_MODE', 'native') == 'native' and t.GUIDANCE_MODE == 'none', 'Capacity cannot alter Adam/losses')
    require(getattr(t, 'DENSIFICATION_SHAPE_MODE', 'raw') == 'raw' and not getattr(t, 'DENSIFICATION_SHAPE_AUDIT', False),
            'Capacity requires raw geometry and its own audit')
    require(t.THERMAL_WEIGHT == .1 and getattr(t, 'THERMAL_BATCH_MODE', 'first') == 'first' and
            not t.THERMAL_DYNAMIC and not t.THERMAL_PROJECT, 'Capacity must retain correct static first-IR supervision')
    require(t.BATCH_SIZE == 4 and 1 <= t.NUM_ITERATIONS <= 30000 and t.MAX_GAUSSIANS == 1500000,
            'Unexpected capacity training budget')
    require((t.DENSIFICATION_START_ITERATION, t.DENSIFICATION_END_ITERATION, t.DENSIFICATION_INTERVAL) == (600, 14900, 100),
            'Density event schedule changed')
    require(t.DENSIFICATION_PERCENT_DENSE == .01 and t.DENSIFICATION_GRAD_THRESHOLD == .0002 and
            t.OPACITY_RESET_INTERVAL == 3000 and t.EXTRA_OPACITY_RESET_ITERATION == 500 and
            not t.USE_RANDOM_BACKGROUND_COLOR, 'Native density/background controls changed')
    require((t.MORTON_ORDERING_INTERVAL, t.MORTON_ORDERING_END_ITERATION) == (5000, 15000), 'Morton schedule changed')
    require(t.LOSS.LAMBDA_L1 == .8 and t.LOSS.LAMBDA_DSSIM == .2, 'RGB loss changed')
    require(Path(t.CAPACITY_COUNT_PLAN).resolve() == COUNT_PLAN and
            Path(t.CAPACITY_SEQUENCE).resolve().parent == SEQUENCE_ROOT, 'Capacity input location changed')
    if dataset is not None:
        require(dataset.dataset_path.resolve() == ROOT / 'data/validation' and len(dataset.data['train']) == 644,
                'Capacity uses only the correct 644-row optimization data')
        require(len(dataset.data['test']) == 92, 'Internal holdout split changed')


def write_audit(trainer):
    path = trainer.output_directory / 'capacity_training_audit.json'
    temporary = path.with_suffix('.json.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(trainer.capacity_audit, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def failed(trainer, phase, iteration, error):
    audit = trainer.capacity_audit
    audit['complete'] = False
    audit['failures'].append({'phase': phase, 'iteration': int(iteration),
                              'type': type(error).__name__, 'message': str(error)})
    write_audit(trainer)


@torch.no_grad()
def initialize(trainer, dataset):
    import Framework
    validate_configuration(trainer, dataset)
    require(getattr(trainer, 'capacity_audit', None) is None, 'Capacity initialization repeated')
    seed = Framework.config.GLOBAL.RANDOM_SEED
    sequence_path = Path(trainer.CAPACITY_SEQUENCE).resolve()
    require(seed in (0, 1) and sequence_path == SEQUENCE_ROOT / f'seed{seed}.json', 'Wrong frozen seed stream')
    g = trainer.model.gaussians
    require(len(g._spatial_means) == 14316 and g.thermal_dc.shape == (14316, 1, 3), 'Initialization is not the fixed raw/static model')
    plan, sequence, manifest = read(COUNT_PLAN), read(sequence_path), read(dataset.dataset_path / 'alignment.json')
    require(plan['initial_count'] == 14316 and plan['steps'] == 30000 and plan['gaussian_steps'] == 41782659400,
            'Fixed population plan changed')
    require([r['iteration'] for r in plan['targets']] == list(range(600, 14901, 100)), 'Missing count targets')
    expected_sequence_sha = {0: '6a1b9af8cbf4179bb2d4aca31cec3b940d348e26e0388f579e4313b71c4c5ef9',
                             1: 'd2d9cf84b3ad63e19438c07987f819f54cf2ba444dc56038e3635af70aa511f3'}[seed]
    require(len(sequence) == 120000 and sequence_digest(sequence) == expected_sequence_sha and sha(sequence_path) == expected_sequence_sha,
            'Frozen row sequence changed')
    require((manifest['width'], manifest['height']) == (320, 240) and len(manifest['train']) == 644, 'Training pixels/split changed')
    mapping = read(WRONG_MAPPING)
    require(mapping['source_manifest_sha256'] == sha(dataset.dataset_path / 'alignment.json'), 'Wrong-map source manifest differs')
    assigned = [row['target_train_row'] for row in mapping['rows']]
    require(len(assigned) == 644 and sorted(assigned) == list(range(644)) and
            all(j != i and assigned[j] == i for i, j in enumerate(assigned)), 'Wrong support map is not the fixed involution')
    for i, row in enumerate(mapping['rows']):
        require(row['source_row'] == i and row['rgb'] == manifest['train'][i]['rgb'] and
                row['original_thermal'] == manifest['train'][i]['thermal'] and
                row['assigned_thermal'] == manifest['train'][assigned[i]]['thermal'], 'Support map row identity differs')
    # All arms read the same source support data; the retained U differs by arm.
    rgb_support, ir_support, darkness = [], [], []
    for i, view in enumerate(dataset.train()):
        require(view.frame_idx == i and view.alpha is None and tuple(view.rgb.shape) == (3, 240, 320), 'Unexpected training view')
        require(bool((view.camera.background_color == 0).all()), 'Auxiliary semantics require fixed black background')
        rgb = view.rgb
        thermal = trainer.thermal_targets[i].to(rgb).div(255.)
        rgb_support.append(support(rgb).to(dtype=torch.bool, device='cpu'))
        ir_support.append(support(thermal).to(dtype=torch.bool, device='cpu'))
        luminance = (rgb * rgb.new_tensor([.2126, .7152, .0722])[:, None, None]).sum(0, keepdim=True)
        darkness.append((1. - luminance / .2).clamp(0., 1.).to('cpu'))
    maps = {}
    for i in range(644):
        d = darkness[i]
        if trainer.CAPACITY_MODE in ('screen', 'error'):
            maps[i] = torch.zeros_like(d)
        elif trainer.CAPACITY_MODE == 'dark':
            maps[i] = d
        elif trainer.CAPACITY_MODE == 'rgb':
            maps[i] = d * rgb_support[i]
        else:
            maps[i] = d * ir_support[assigned[i] if trainer.CAPACITY_MODE == 'wrong' else i]
    trainer.capacity_maps = maps
    trainer.train_sampler.id_sampler = FixedSequenceSampler(sequence, 644)
    trainer.capacity_targets = {row['iteration']: row['count'] for row in plan['targets']}
    counts, prefix, current = [], [0], 14316
    for iteration in range(30000):
        current = trainer.capacity_targets.get(iteration, current)
        require(0 < current <= 1500000, 'Invalid population target')
        counts.append(current)
        prefix.append(prefix[-1] + current)
    require(prefix[-1] == 41782659400, 'Population integral changed')
    trainer.capacity_counts, trainer.capacity_budget_prefix = tuple(counts), tuple(prefix)
    g._capacity_scores = torch.zeros((14316, 3), dtype=torch.float32, device=g._spatial_means.device)
    trainer.capacity_audit = {'schema': SCHEMA, 'mode': trainer.CAPACITY_MODE, 'seed': seed, 'complete': False,
        'completed_steps': 0, 'rgb_observations': 0, 'correct_ir_observations': 0, 'auxiliary_calls': 0,
        'gaussian_steps': 0, 'thermal_loss_coefficient_sum': 0., 'window_start': 0, 'window_samples': 0,
        'density_events': [], 'first_eight_steps': [], 'last_step': None, 'failures': [],
        'source_bindings': {str(p): sha(p) for p in (PROTOCOL, COUNT_PLAN, sequence_path, WRONG_MAPPING,
                                                    dataset.dataset_path / 'alignment.json')},
        'view_sequence_sha256': expected_sequence_sha,
        'support_sha256': {str(i): tensor_sha(value) for i, value in maps.items()},
        'support_assignment': assigned if trainer.CAPACITY_MODE == 'wrong' else list(range(644)),
        'auxiliary_order_scope': 'own native order; not guaranteed equal to a separate RGB forward',
        'population_scope': 'equal per-step training N; exported post-cleanup N and compute may differ'}
    write_audit(trainer)


def state(trainer):
    audit = getattr(trainer, 'capacity_audit', None)
    require(audit is not None and audit['schema'] == SCHEMA and audit['mode'] == trainer.CAPACITY_MODE and
            not audit['complete'] and not audit['failures'], 'Missing, completed, or failed capacity state')
    return audit


class TrainingStep:
    def __init__(self, trainer, iteration):
        self.trainer, self.iteration = trainer, int(iteration)
        self.records, self.observed = [], False

    def __enter__(self):
        t = self.trainer
        audit = state(t)
        require(audit['completed_steps'] == t.model.num_iterations_trained == self.iteration, 'Capacity step sequence differs')
        require(t.train_sampler.id_sampler.current_id == self.iteration * 4, 'Frozen view cursor differs')
        require(len(t.model.gaussians._spatial_means) == t.capacity_counts[self.iteration], 'Step N differs from fixed budget')
        self.n = len(t.model.gaussians._spatial_means)
        return self

    def record(self, kind, frame_idx, coefficient):
        self.records.append((kind, int(frame_idx), float(coefficient)))

    def observe(self, view, prediction, target):
        t, audit = self.trainer, state(self.trainer)
        require(not self.observed and self.iteration < t.DENSIFICATION_END_ITERATION, 'Repeated or late auxiliary observation')
        require(int(view.frame_idx) == t.train_sampler.id_sampler.indices[self.iteration * 4], 'Auxiliary is not the first RGB slot')
        maps = ops.attribution_pixel_maps(prediction, target, t.capacity_maps[int(view.frame_idx)].to(target))
        values = ops.visibility_adjoint(t.model.gaussians, view, maps)
        with torch.no_grad():
            scores = t.model.gaussians._capacity_scores
            require(scores is not None and scores.shape == values.shape == (self.n, 3), 'Attribution rows differ from model')
            torch.maximum(scores, values, out=scores)
        audit['auxiliary_calls'] += 1
        audit['window_samples'] += 1
        self.observed = True

    def __exit__(self, kind, error, traceback):
        t = self.trainer
        if error is not None:
            failed(t, 'training_step', self.iteration, error)
            return False
        try:
            audit = state(t)
            rows = list(t.train_sampler.id_sampler.indices[self.iteration * 4:(self.iteration + 1) * 4])
            expected = [('rgb', rows[0], .25), ('ir', rows[0], .1)] + [('rgb', i, .25) for i in rows[1:]]
            require(self.records == expected, 'Actual RGB/IR identities, order, or loss coefficients differ')
            require(self.observed == (self.iteration < t.DENSIFICATION_END_ITERATION), 'Auxiliary observation count differs')
            require(t.train_sampler.id_sampler.current_id == (self.iteration + 1) * 4, 'Sampler consumed extra views')
            require(len(t.model.gaussians._spatial_means) == self.n, 'Training step unexpectedly changed topology')
            audit['completed_steps'] += 1
            audit['rgb_observations'] += 4
            audit['correct_ir_observations'] += 1
            audit['thermal_loss_coefficient_sum'] += .1
            audit['gaussian_steps'] += self.n
            row = {'iteration': self.iteration, 'rgb': rows, 'correct_ir': rows[0], 'N': self.n,
                   'auxiliary': self.observed}
            if len(audit['first_eight_steps']) < 8:
                audit['first_eight_steps'].append(row)
            audit['last_step'] = row
        except BaseException as failure:
            failed(t, 'step_audit', self.iteration, failure)
            raise
        return False


@torch.no_grad()
def densify(trainer, iteration):
    t, g = trainer, trainer.model.gaussians
    audit = state(t)
    require(audit['completed_steps'] == t.model.num_iterations_trained == iteration and iteration in t.capacity_targets,
            'Unregistered density event')
    require(not audit['density_events'] or audit['density_events'][-1]['iteration'] < iteration, 'Repeated density event')
    require(audit['window_samples'] == iteration - audit['window_start'], 'Incomplete attribution window')
    torch.cuda.synchronize(g._spatial_means.device)
    started = time.perf_counter()
    n = len(g._spatial_means)
    require(n == t.capacity_counts[iteration - 1], 'Population changed outside registered density events')
    event = {'iteration': int(iteration), 'N_before': n, 'target_N': t.capacity_targets[iteration],
             'window_start': audit['window_start'], 'window_samples': audit['window_samples'], 'complete': False}
    try:
        require(g._capacity_scores is not None and g._capacity_scores.shape == (n, 3), 'Attribution row cache invalid')
        screen = g.densification_info[1] / g.densification_info[0].clamp_min(1.)
        score = screen if t.CAPACITY_MODE == 'screen' else g._capacity_scores[:, 0]
        alive, small = ops.native_survival_and_size(g, iteration > t.OPACITY_RESET_INTERVAL)
        chosen = ops.select_population(alive, small, score, screen, g._opacities.flatten(), event['target_N'])
        event.update({key: value for key, value in chosen.items() if not torch.is_tensor(value)})
        event.update(selected_mask_sha256=tensor_sha(chosen['selected_mask']),
                     extra_prune_mask_sha256=tensor_sha(chosen['extra_prune_mask']),
                     score_sha256=tensor_sha(score), raw_screen_sha256=tensor_sha(screen),
                     original_threshold_candidates=int((screen >= .0002).sum().item()),
                     selected_zero_attribution=int((chosen['selected_mask'] & (g._capacity_scores[:, 0] == 0)).sum().item()))
        # The original row cache must not be indexed by the appended population.
        # This event consumes it; reset after native append/prune has succeeded.
        g._capacity_scores = None
        native = {}
        g.adaptive_density_control(.0002, .005, iteration > t.OPACITY_RESET_INTERVAL,
            shape_mode='raw', audit_event=native, selection_mask=chosen['selected_mask'],
            additional_prune_mask=chosen['extra_prune_mask'])
        require(len(g._spatial_means) == event['target_N'], 'Actual native final N missed the fixed target')
        require(native['clone_count'] == chosen['clone_count'] and native['split_parent_count'] == chosen['split_parent_count'],
                'Native clone/split counts differ from selection')
        require(native['prune_counts']['union'] == n - chosen['survivor_count'] + chosen['split_parent_count'] + chosen['extra_prune_count'],
                'Unexpected child pruning or parent survival')
        for attr in ('_spatial_means', '_temporal_means', '_spatial_scales', '_temporal_scales'):
            require(bool(torch.isfinite(getattr(g, attr)).all()), 'Nonfinite native child geometry')
        if iteration < t.DENSIFICATION_END_ITERATION:
            g.reset_densification_info()
            g._capacity_scores = torch.zeros((event['target_N'], 3), dtype=torch.float32, device=g._spatial_means.device)
        audit['window_start'], audit['window_samples'] = int(iteration), 0
        torch.cuda.synchronize(g._spatial_means.device)
        event.update(N_after=len(g._spatial_means), native=native, complete=True, seconds=time.perf_counter() - started)
        audit['density_events'].append(event)
        if t.requires_empty_cache:
            torch.cuda.empty_cache()
    except BaseException as error:
        audit['density_events'].append(event)
        failed(t, 'density', iteration, error)
        raise


def before_recovery(trainer):
    t, audit = trainer, state(trainer)
    steps = t.model.num_iterations_trained
    require(audit['completed_steps'] == steps and audit['gaussian_steps'] == t.capacity_budget_prefix[steps],
            'Recovery training population/step audit differs')
    require(audit['rgb_observations'] == 4 * steps and audit['correct_ir_observations'] == steps and
            audit['auxiliary_calls'] == min(steps, 14900), 'Recovery observation counts differ')
    require(t.train_sampler.id_sampler.current_id == 4 * steps, 'Recovery sampler cursor differs')
    require(math.isclose(audit['thermal_loss_coefficient_sum'], .1 * steps, rel_tol=0, abs_tol=1e-8),
            'Accumulated IR coefficient differs')
    if steps % 5000 == 0 or steps == t.NUM_ITERATIONS:
        require(all(sha(path) == digest for path, digest in audit['source_bindings'].items()), 'Capacity input changed during training')
        write_audit(t)


@torch.no_grad()
def finalize(trainer, count_before_cleanup):
    before_recovery(trainer)
    t, audit = trainer, state(trainer)
    require(audit['completed_steps'] == t.NUM_ITERATIONS, 'Capacity training stopped before its endpoint')
    expected = [i for i in range(600, 14901, 100) if i < t.NUM_ITERATIONS]
    require([event['iteration'] for event in audit['density_events']] == expected and
            all(event['complete'] for event in audit['density_events']), 'Missing completed density events')
    require(count_before_cleanup == t.capacity_counts[t.NUM_ITERATIONS - 1], 'Pre-cleanup population differs')
    audit['N_before_final_cleanup'] = count_before_cleanup
    audit['N_after_final_cleanup'] = len(t.model.gaussians._spatial_means)
    t.model.gaussians._capacity_scores = None
    audit['complete'] = True
    write_audit(t)
