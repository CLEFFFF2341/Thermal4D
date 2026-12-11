"""CPU checkpoint/lineage audit for the 2026-11-06 user-authorized recovery."""
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def protocol(name):
    data = json.loads((ROOT / 'reports/thermal_v2' / name / 'protocol.json').read_text())
    for path, expected in data['source_sha256'].items():
        assert sha(ROOT / path) == expected, path
    assert len(data['training_indices']) == 640 and len(data['validation_indices']) == 96
    assert not set(data['training_indices']) & set(data['validation_indices'])
    return data


def expected_trace(indices, start, end):
    result = []
    old_epoch = None
    for position in range(start, end):
        epoch, offset = divmod(position, len(indices))
        if old_epoch != epoch:
            permutation = np.random.default_rng(np.random.SeedSequence([0, epoch])).permutation(len(indices))
            old_epoch = epoch
        result.append(indices[int(permutation[offset])])
    return result


def trace_sha(trace):
    return hashlib.sha256(np.asarray(trace, dtype='<i4').tobytes()).hexdigest()


def load_fixed(path):
    before = path.stat()
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    digest = sha(path)
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    assert checkpoint['step'] == 25000
    rng = checkpoint['rng']
    assert set(rng) == {'python', 'numpy', 'cpu', 'cuda'}
    assert rng['cpu'].dtype == torch.uint8 and len(rng['cpu']) > 0
    assert len(rng['cuda']) == 1 and rng['cuda'][0].dtype == torch.uint8
    return checkpoint, digest, before.st_size


def audit_r9():
    name = 'round9_unit_rgb_s0'
    out = ROOT / 'reports/thermal_v2/round9_pause_resume_checkpoint_audit_20261106.json'
    assert not out.exists()
    p = protocol(name)
    c, digest, size = load_fixed(ROOT / 'reports/thermal_v2' / name / 'canonical.pt')
    assert c['mode'] == 'rgb' and c['seed'] == 0
    assert c['reference_revision'] == p['reference_revision']
    assert c['hidden'] == p['hidden'] and c['optim'] == p['optimization']
    values = c['gaussians']
    assert len(values) == 23 and values[0] == 3
    count = len(values[1])
    assert 0 < count <= 200000
    for i, value in enumerate(values):
        if torch.is_tensor(value):
            assert value.device.type == 'cpu' and torch.isfinite(value).all(), i
    deformation = values[2]
    assert 'position_unit' in deformation
    assert abs(float(deformation['position_unit']) - c['extent']) < 1e-7
    for key, value in deformation.items():
        assert value.device.type == 'cpu' and torch.isfinite(value).all(), key
    slots = {'xyz': 1, 'f_dc': 3, 'f_rest': 4, 'thermal_dc': 5, 'thermal_rest': 6,
             'scaling': 7, 'rotation': 8, 'opacity': 9, 'thermal_opacity': 10,
             'logit_modality': 11, 'embedding': 12, 'thermal_embedding': 13}
    # The pinned get_mlp_parameters returns named_parameters except offsets.
    # All deformation state entries are parameters except position_unit.
    deformation_parameters = [(k, v) for k, v in deformation.items() if k not in {'position_unit', 'offsets'}]
    optimizer = values[21]
    records = {}
    observed_ids = set()
    for group in optimizer['param_groups']:
        name = group['name']
        if name == 'deformation':
            params = deformation_parameters
        elif name == 'offsets':
            params = [('offsets', deformation['offsets'])]
        else:
            params = [(name, values[slots[name]])]
        assert len(group['params']) == len(params), name
        for param_id, (param_name, param) in zip(group['params'], params):
            assert param_id not in observed_ids
            observed_ids.add(param_id)
            state = optimizer['state'].get(param_id)
            key = name + '/' + param_name
            if state is None:
                records[key] = None
                continue
            assert all(state[k].shape == param.shape and torch.isfinite(state[k]).all() for k in ['exp_avg', 'exp_avg_sq']), key
            assert float(state['step']) == 25000, (key, float(state['step']))
            records[key] = float(state['step'])
    assert set(optimizer['state']).issubset(observed_ids)
    for name in ['xyz', 'f_dc', 'f_rest', 'opacity', 'scaling', 'rotation', 'embedding']:
        assert records[name + '/' + name] == 25000
    assert c['observation'] is None
    expected = expected_trace(p['training_indices'], 2000, 100000)
    result = dict(checks_passed=True, run='reports/thermal_v2/round9_unit_rgb_s0',
        completed_steps=c['step'], mode=c['mode'], seed=c['seed'], checkpoint_sha256=digest,
        checkpoint_bytes=size, gaussians=count, optimizer_steps=records,
        all_parameters_and_moments_finite=True, optimizer_state_shapes_valid=True,
        inactive_parameters_without_adam_state=[k for k, v in records.items() if v is None],
        extent=c['extent'], position_unit=float(deformation['position_unit']),
        reference_revision=c['reference_revision'], captured_tuple_length=len(values),
        checkpoint_unchanged_during_read=True, tensor_load_location='cpu',
        rng_keys=sorted(c['rng']), rng_saved=True, absolute_warmup_until=c['thermal_warmup_until'],
        rgb_resume_warmup_note='Frozen RGB driver resets this unused RGB-only field to 25500 on resume; no IR loss is active.',
        source_manifest_entries=len(p['source_sha256']), source_manifest_unchanged=True,
        sampling=dict(start_position=2000, end_position=100000, draws=98000,
            expected_trace_sha256=trace_sha(expected), checkpoint_contains_actual_trace=False,
            actual_trace_verified=False,
            evidence='Deterministic replay expectation from the unchanged sampler source, seed, split and checkpoint step; canonical checkpoint does not serialize its local sampler trace.'),
        training_parameters_modified=False, strict_uninterrupted_cuda_equivalence_claimed=False,
        source_sha256=sha(Path(__file__)))
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in {'optimizer_steps', 'inactive_parameters_without_adam_state'}}))


def enrich_r10():
    import Framework
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml', require_custom_config=True)
    name = 'round10_feature_ir_s0'
    p = protocol(name)
    c, digest, size = load_fixed(ROOT / 'reports/thermal_v2' / name / 'checkpoint.pt')
    trainer = c['trainer']
    sampler = trainer.train_sampler
    assert sampler.start_position == 2000 and sampler.position == 100000 and len(sampler.trace) == 98000
    assert sampler.seed == 0 and sampler.num_elements == 640
    expected = expected_trace(p['training_indices'], 2000, 100000)
    assert sampler.trace == expected
    assert trainer.shared_feature_thermal and trainer.shared_feature_start == 500
    out = ROOT / 'reports/thermal_v2/round10_pause_resume_checkpoint_audit_20261106.json'
    audit = json.loads(out.read_text())
    assert audit['checks_passed'] and audit['completed_steps'] == 25000
    audit.update(checkpoint_sha256=digest, rng_keys=sorted(c['rng']), rng_saved=True,
        source_manifest_entries=len(p['source_sha256']), source_manifest_unchanged=True,
        shared_feature_start=trainer.shared_feature_start, shared_feature_thermal=trainer.shared_feature_thermal,
        sampling=dict(start_position=sampler.start_position, end_position=sampler.position,
            draws=len(sampler.trace), trace_sha256=trace_sha(sampler.trace),
            expected_trace_sha256=trace_sha(expected), actual_trace_verified=True,
            first_16=sampler.trace[:16], last_16=sampler.trace[-16:]),
        supplemental_source_sha256=sha(Path(__file__)), strict_uninterrupted_cuda_equivalence_claimed=False)
    out.write_text(json.dumps(audit, indent=2))
    print(json.dumps({k: audit[k] for k in ['checks_passed', 'checkpoint_sha256', 'sampling', 'source_manifest_entries']}))
    Framework.teardown()


if __name__ == '__main__':
    torch.set_num_threads(2)
    audit_r9()
    gc.collect()
    enrich_r10()
