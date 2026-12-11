"""Audit 25k -> 30k recovery state on CPU; does not train or modify checkpoints."""
import argparse
import gc
import json
import sys
from pathlib import Path

import torch

from audit_pause_resume_checkpoints import expected_trace, sha, trace_sha

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/thermal_v2'
sys.path.insert(0, str(ROOT / 'src'))
FULL_TRACE_SHA256 = 'baa2bbc09b64ec3814170821411f18020e4ea5e56f276fdabdd9284d09371387'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def validate_rng(rng):
    assert set(rng) == {'python', 'numpy', 'cpu', 'cuda'}
    assert isinstance(rng['python'], tuple) and isinstance(rng['numpy'], tuple)
    assert rng['cpu'].device.type == 'cpu' and rng['cpu'].dtype == torch.uint8 and len(rng['cpu']) > 0
    assert len(rng['cuda']) == 1 and rng['cuda'][0].dtype == torch.uint8 and len(rng['cuda'][0]) > 0


def load_checkpoint(path, step):
    before = path.stat()
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    digest = sha(path)
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    assert checkpoint['step'] == step
    validate_rng(checkpoint['rng'])
    return checkpoint, dict(path=str(path.relative_to(ROOT)), step=step, bytes=before.st_size, sha256=digest)


def protocols(old, new):
    previous, resumed = [read_json(path / 'protocol.json') for path in [old, new]]
    for key in ['source_sha256', 'training_indices', 'validation_indices', 'official_test_used']:
        assert previous[key] == resumed[key], key
    assert not previous['official_test_used']
    assert len(previous['training_indices']) == 640 and len(previous['validation_indices']) == 96
    for path, digest in previous['source_sha256'].items():
        assert sha(ROOT / path) == digest, path
    for key, value in previous['arguments'].items():
        if key not in {'name', 'resume'}:
            assert resumed['arguments'][key] == value, key
    return previous


def state_steps(optimizer, named_parameters):
    steps = {}
    optimizer_parameters = [p for group in optimizer.param_groups for p in group['params']]
    assert len(optimizer_parameters) == len(set(optimizer_parameters))
    assert set(optimizer_parameters) == set(named_parameters.values())
    for name, param in named_parameters.items():
        assert param.device.type == 'cpu' and torch.isfinite(param).all(), name
        state = optimizer.state.get(param)
        if state is None:
            steps[name] = None
        else:
            assert all(state[k].shape == param.shape and torch.isfinite(state[k]).all() for k in ['exp_avg', 'exp_avg_sq']), name
            steps[name] = float(state['step'])
    return steps


def feature_snapshot(checkpoint, start_position):
    trainer = checkpoint['trainer']
    gs = trainer.model.gaussians
    assert trainer.model.num_iterations_trained == checkpoint['step']
    assert trainer.renderer.model is trainer.model
    assert trainer.shared_feature_start == 500 and trainer.shared_feature_warmup_until == 1000
    assert trainer.shared_feature_thermal
    assert gs.thermal_dc.shape == (len(gs.spatial_means), 4, 5)
    assert 1400000 < len(gs.spatial_means) <= 1500000
    named = {}
    for group in gs.optimizer.param_groups:
        assert len(group['params']) == 1
        param = group['params'][0]
        # Public scale, opacity and rotation properties apply activations;
        # Adam must bind to the stored leaf parameter before that transform.
        attribute = group['name'] if group['name'] == 'thermal_dc' else '_' + group['name']
        assert param is getattr(gs, attribute), group['name']
        named['gaussians/' + group['name']] = param
    steps = state_steps(gs.optimizer, named)
    steps.update(state_steps(trainer.shared_feature_optimizer,
        {'decoder/' + k: v for k, v in trainer.model.shared_spectral_decoder.named_parameters()}))
    assert all(v is not None for v in steps.values())
    for key, value in steps.items():
        expected_step = checkpoint['step'] - (500 if key.startswith('decoder/') or key == 'gaussians/thermal_dc' else 0)
        assert value == expected_step, (key, value, expected_step)
    sampler = trainer.train_sampler
    assert sampler.seed == 0 and sampler.num_elements == 640
    assert sampler.start_position == start_position and sampler.position == checkpoint['step'] * 4
    assert len(sampler.trace) == sampler.position - sampler.start_position
    return dict(optimizer_steps=steps, gaussians=len(gs.spatial_means),
                feature_shape=list(gs.thermal_dc.shape), absolute_warmup_until=1000), list(sampler.trace)


def canonical_snapshot(checkpoint, protocol):
    assert checkpoint['mode'] == 'rgb' and checkpoint['seed'] == 0 and checkpoint['observation'] is None
    assert checkpoint['reference_revision'] == protocol['reference_revision']
    assert checkpoint['hidden'] == protocol['hidden'] and checkpoint['optim'] == protocol['optimization']
    values = checkpoint['gaussians']
    assert len(values) == 23 and values[0] == 3
    count = len(values[1])
    assert 0 < count <= 200000
    for value in values:
        if torch.is_tensor(value):
            assert value.device.type == 'cpu' and torch.isfinite(value).all()
    deformation = values[2]
    for value in deformation.values():
        assert value.device.type == 'cpu' and torch.isfinite(value).all()
    assert abs(float(deformation['position_unit']) - checkpoint['extent']) < 1e-7
    slots = {'xyz': 1, 'f_dc': 3, 'f_rest': 4, 'thermal_dc': 5, 'thermal_rest': 6,
             'scaling': 7, 'rotation': 8, 'opacity': 9, 'thermal_opacity': 10,
             'logit_modality': 11, 'embedding': 12, 'thermal_embedding': 13}
    deformation_parameters = [(k, v) for k, v in deformation.items() if k not in {'position_unit', 'offsets'}]
    optimizer = values[21]
    steps, ids = {}, set()
    for group in optimizer['param_groups']:
        name = group['name']
        params = deformation_parameters if name == 'deformation' else [('offsets', deformation['offsets'])] if name == 'offsets' else [(name, values[slots[name]])]
        assert len(group['params']) == len(params), name
        for param_id, (param_name, param) in zip(group['params'], params):
            assert param_id not in ids
            ids.add(param_id)
            state = optimizer['state'].get(param_id)
            key = name + '/' + param_name
            steps[key] = None
            if state is not None:
                assert all(state[k].shape == param.shape and torch.isfinite(state[k]).all() for k in ['exp_avg', 'exp_avg_sq']), key
                assert float(state['step']) == checkpoint['step'], (key, float(state['step']))
                steps[key] = float(state['step'])
    assert set(optimizer['state']).issubset(ids)
    for name in ['xyz', 'f_dc', 'f_rest', 'opacity', 'scaling', 'rotation', 'embedding']:
        assert steps[name + '/' + name] == checkpoint['step']
    return dict(optimizer_steps=steps, gaussians=count, extent=checkpoint['extent'],
                position_unit=float(deformation['position_unit']), absolute_warmup_until=checkpoint['thermal_warmup_until'])


def verify_delta(before, after):
    assert before.keys() == after.keys()
    result = {}
    for key in before:
        if before[key] is None:
            assert after[key] is None, key
            result[key] = None
        else:
            assert after[key] is not None and after[key] - before[key] == 5000, key
            result[key] = after[key] - before[key]
    return result


def audit(round_number):
    names = {9: ('round9_unit_rgb_s0', 'round9_unit_rgb_resume25000_s0', 'canonical.pt'),
             10: ('round10_feature_ir_s0', 'round10_feature_ir_resume25000_s0', 'checkpoint.pt')}
    logical_name, segment_name, checkpoint_name = names[round_number]
    old = REPORTS / logical_name / 'recovery_before_20261106'
    new = REPORTS / segment_name
    out = REPORTS / f'round{round_number}_recovered_training_audit_20261106.json'
    assert not out.exists(), 'Preserve any previous audit'
    assert read_json(new / 'complete.json')['completed_steps'] == 30000
    protocol = protocols(old, new)
    original_audit = read_json(REPORTS / f'round{round_number}_pause_resume_checkpoint_audit_20261106.json')
    before, before_file = load_checkpoint(old / checkpoint_name, 25000)
    assert before_file['sha256'] == original_audit['checkpoint_sha256']
    if round_number == 10:
        before_state, before_trace = feature_snapshot(before, 2000)
    else:
        before_state = canonical_snapshot(before, protocol)
    del before
    gc.collect()
    after, after_file = load_checkpoint(new / checkpoint_name, 30000)
    if round_number == 10:
        after_state, after_trace = feature_snapshot(after, 100000)
    else:
        after_state = canonical_snapshot(after, protocol)
    deltas = verify_delta(before_state['optimizer_steps'], after_state['optimizer_steps'])
    prior_expected = expected_trace(protocol['training_indices'], 2000, 100000)
    latter_expected = expected_trace(protocol['training_indices'], 100000, 120000)
    full_expected = prior_expected + latter_expected
    assert trace_sha(full_expected) == FULL_TRACE_SHA256
    segment_sampling = read_json(new / 'sampling_audit.json')
    assert segment_sampling['draws'] == 20000 and segment_sampling['start_position'] == 100000
    assert segment_sampling['end_position'] == 120000
    assert segment_sampling['trace_sha256'] == trace_sha(latter_expected)
    assert segment_sampling['first_16'] == latter_expected[:16] and segment_sampling['last_16'] == latter_expected[-16:]
    sampling = dict(segment_audit=segment_sampling, full_expected_trace_sha256=FULL_TRACE_SHA256,
                    prior_draws=98000, resumed_draws=20000, full_draws=118000)
    if round_number == 10:
        assert before_trace == prior_expected and after_trace == latter_expected
        actual_full = before_trace + after_trace
        assert trace_sha(actual_full) == FULL_TRACE_SHA256
        saved_rng = torch.load(new / 'rng.pt', map_location='cpu', weights_only=False)
        validate_rng(saved_rng)
        assert torch.equal(saved_rng['cpu'], after['rng']['cpu'])
        assert all(torch.equal(a, b) for a, b in zip(saved_rng['cuda'], after['rng']['cuda']))
        assert saved_rng['python'] == after['rng']['python']
        a, b = saved_rng['numpy'], after['rng']['numpy']
        assert a[0] == b[0] and (a[1] == b[1]).all() and a[2:] == b[2:]
        sampling.update(full_actual_trace_sha256=trace_sha(actual_full),
                        full_actual_trace_verified=True, prior_actual_trace_verified=True)
    else:
        assert before_state['absolute_warmup_until'] == 1000 and after_state['absolute_warmup_until'] == 25500
        sampling.update(full_actual_trace_verified=False, prior_actual_trace_verified=False,
            note='R9 checkpoints do not serialize local sampler traces. The new segment has an actual trace digest, but the prior segment is verified only against deterministic replay expectations, frozen code and checkpoint step.')
    result = dict(checks_passed=True, logical_run=logical_name, continuation_run=segment_name,
        completed_steps=30000, resume_step=25000, checkpoint_files=[before_file, after_file],
        optimizer_step_deltas=deltas, states=[before_state, after_state],
        sampling=sampling, rng_keys=['cpu', 'cuda', 'numpy', 'python'],
        final_rng_matches_checkpoint=True if round_number == 10 else None,
        all_parameters_and_moments_finite=True, checkpoint_unchanged_during_each_read=True,
        tensor_load_location='cpu', source_manifest_unchanged=True,
        source_manifest_entries=len(protocol['source_sha256']), official_test_used=False,
        training_parameters_modified=False, strict_uninterrupted_cuda_equivalence_claimed=False,
        scope='Serialized optimizer/RNG continuity and fixed training sampling, not a quality claim or proof of bitwise equality to uninterrupted CUDA training.',
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), ROOT / 'deployment/audit_pause_resume_checkpoints.py']})
    if round_number == 9:
        result['rgb_warmup_note'] = 'Frozen RGB resume changes an unused IR warmup field to 25500; this RGB arm never computes an IR loss.'
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(checks_passed=True, round=round_number, output=str(out),
        optimizer_active_state_count=sum(v is not None for v in deltas.values()),
        optimizer_delta=5000, full_actual_trace_verified=sampling['full_actual_trace_verified'])))
    del after
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round', choices=['9', '10', 'both'], default='both')
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]
    torch.set_num_threads(2)
    rounds = [9, 10] if args.round == 'both' else [int(args.round)]
    if 10 in rounds:
        import Framework
        Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml', require_custom_config=True)
    try:
        for number in rounds:
            audit(number)
    finally:
        if 10 in rounds:
            Framework.teardown()


if __name__ == '__main__':
    main()
